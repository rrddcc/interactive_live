# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Copyright 2025 Mistral AI and the HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.

"""Audio-only assembly of Voxtral Realtime and the Qwen3.5 text decoder."""

from dataclasses import dataclass

import torch
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPooling, ModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, torch_compilable_check

from .configuration_stream_vad_mistral import (
    StreamVADMistralQwen35Config,
)
from .modeling_audio_encoder import (
    VoxtralRealtimeEncoder,
    VoxtralRealtimeEncoderOutput,
)
from .modeling_llm import Qwen3_5TextModel


@dataclass(frozen=True)
class _AudioFeatureBatch:
    """One convolution batch while preserving the original audio indices."""

    indices: tuple[int, ...]
    max_feature_length: int


def _resolve_audio_feature_lengths(
    input_features: torch.Tensor,
    feature_attention_mask: torch.Tensor | None,
    audio_feature_lengths: torch.Tensor | None,
    *,
    encoder_stride: int,
    adapter_downsample_factor: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Validate full-audio lengths and derive the post-convolution lengths."""
    if input_features.ndim not in (2, 3):
        raise ValueError(
            "input_features must be padded [num_audios, num_mel_bins, frames] "
            "or packed [num_mel_bins, total_frames], "
            f"got {tuple(input_features.shape)}."
        )

    is_packed = input_features.ndim == 2
    if is_packed:
        if audio_feature_lengths is None:
            raise ValueError(
                "Packed input_features require audio_feature_lengths so each "
                "complete audio can be reconstructed."
            )
        audio_feature_lengths = torch.as_tensor(
            audio_feature_lengths,
            device=input_features.device,
        )
        num_audios = audio_feature_lengths.numel()
        if feature_attention_mask is not None:
            raise ValueError(
                "Packed input_features use audio_feature_lengths and must not "
                "include feature_attention_mask."
            )
    else:
        num_audios = input_features.shape[0]
        if audio_feature_lengths is None and feature_attention_mask is not None:
            if (
                feature_attention_mask.ndim != 2
                or feature_attention_mask.shape[0] != num_audios
                or feature_attention_mask.shape[1] != input_features.shape[-1]
            ):
                raise ValueError(
                    "feature_attention_mask must match input_features' audio and frame dimensions, "
                    f"got {tuple(feature_attention_mask.shape)}."
                )
            audio_feature_lengths = feature_attention_mask.sum(dim=1)
        elif audio_feature_lengths is None:
            audio_feature_lengths = torch.full(
                (num_audios,),
                input_features.shape[-1],
                dtype=torch.long,
                device=input_features.device,
            )
        else:
            audio_feature_lengths = torch.as_tensor(
                audio_feature_lengths,
                device=input_features.device,
            )

    if num_audios == 0:
        raise ValueError("At least one audio input is required.")

    if audio_feature_lengths.ndim != 1 or audio_feature_lengths.numel() != num_audios:
        raise ValueError(
            "audio_feature_lengths must contain one value per full audio: "
            f"expected {num_audios}, got shape {tuple(audio_feature_lengths.shape)}."
        )
    audio_feature_lengths = audio_feature_lengths.to(dtype=torch.long).contiguous()
    if torch.any(audio_feature_lengths <= 0):
        raise ValueError(
            "audio_feature_lengths must be positive, got "
            f"{audio_feature_lengths.tolist()}."
        )
    if is_packed:
        total_frames = int(audio_feature_lengths.sum().item())
        if total_frames != input_features.shape[-1]:
            raise ValueError(
                "Packed input_features width must equal the sum of "
                f"audio_feature_lengths: {input_features.shape[-1]} != "
                f"{total_frames}."
            )
    elif torch.any(audio_feature_lengths > input_features.shape[-1]):
        raise ValueError(
            "audio_feature_lengths cannot exceed the padded feature width "
            f"{input_features.shape[-1]}, got {audio_feature_lengths.tolist()}."
        )

    encoder_lengths = torch.div(
        audio_feature_lengths,
        encoder_stride,
        rounding_mode="floor",
    )
    if torch.any(encoder_lengths <= 0):
        raise ValueError(
            "Every full audio must produce at least one encoder token, got "
            f"encoder lengths {encoder_lengths.tolist()}."
        )
    if torch.any(encoder_lengths % adapter_downsample_factor != 0):
        raise ValueError(
            "Every full audio encoder length must be divisible by the audio "
            f"adapter factor {adapter_downsample_factor}, got "
            f"{encoder_lengths.tolist()}."
        )
    return audio_feature_lengths, encoder_lengths


def _build_audio_feature_batches(
    audio_feature_lengths: torch.LongTensor,
    *,
    max_batch_size: int,
    max_padded_frames: int,
    min_padding_efficiency: float,
) -> list[_AudioFeatureBatch]:
    """Build adaptive convolution batches for variable-length full audios."""
    lengths = [int(length) for length in audio_feature_lengths.tolist()]

    def can_share_batch(indices: list[int]) -> bool:
        max_length = max(lengths[index] for index in indices)
        padded_frames = len(indices) * max_length
        real_frames = sum(lengths[index] for index in indices)
        return (
            len(indices) <= max_batch_size
            and padded_frames <= max_padded_frames
            and real_frames / padded_frames >= min_padding_efficiency
        )

    original_indices = list(range(len(lengths)))
    if can_share_batch(original_indices):
        return [
            _AudioFeatureBatch(
                indices=tuple(original_indices),
                max_feature_length=max(lengths),
            )
        ]

    # Stable descending order makes the maximum length fixed while a bucket is
    # being filled.  Original indices are retained and restored after forward.
    sorted_indices = sorted(original_indices, key=lambda index: (-lengths[index], index))
    batches: list[_AudioFeatureBatch] = []
    current: list[int] = []
    for index in sorted_indices:
        candidate = [*current, index]
        if current and not can_share_batch(candidate):
            batches.append(
                _AudioFeatureBatch(
                    indices=tuple(current),
                    max_feature_length=max(lengths[item] for item in current),
                )
            )
            current = [index]
        else:
            # A single over-budget full audio is valid and runs alone.
            current = candidate
    if current:
        batches.append(
            _AudioFeatureBatch(
                indices=tuple(current),
                max_feature_length=max(lengths[item] for item in current),
            )
        )
    return batches


def _gather_audio_feature_batch(
    input_features: torch.Tensor,
    audio_feature_lengths: torch.LongTensor,
    batch: _AudioFeatureBatch,
) -> torch.Tensor:
    """Materialize one padded convolution bucket from padded or packed Mel features."""
    indices = torch.tensor(
        batch.indices,
        dtype=torch.long,
        device=input_features.device,
    )
    if input_features.ndim == 3:
        # Slice the global time dimension before index_select.  This avoids a
        # full-width copy when one very long audio shares a collator batch with
        # many short audios.
        return input_features[
            :, :, : batch.max_feature_length
        ].index_select(0, indices).contiguous()

    lengths = [int(length) for length in audio_feature_lengths.tolist()]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    sequences = [
        input_features[
            :, offsets[index] : offsets[index + 1]
        ].transpose(0, 1)
        for index in batch.indices
    ]
    batch_features = nn.utils.rnn.pad_sequence(
        sequences,
        batch_first=True,
    ).transpose(1, 2)
    if batch_features.shape[-1] != batch.max_feature_length:
        raise RuntimeError(
            "Packed audio bucket produced an unexpected feature width: "
            f"{batch_features.shape[-1]} != {batch.max_feature_length}."
        )
    return batch_features.contiguous()


class StreamVADMistralQwen35AudioAdapter(nn.Module):
    """Convert the 25 Hz audio encoder states into 12.5 Hz Qwen3.5 token embeddings."""

    def __init__(self, config: StreamVADMistralQwen35Config):
        super().__init__()
        self.downsample_factor = config.audio_adapter_downsample_factor
        self.linear_1 = nn.Linear(
            config.audio_config.hidden_size * self.downsample_factor,
            config.text_config.hidden_size,
            bias=False,
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.hidden_size,
            bias=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[1] % self.downsample_factor:
            raise ValueError(
                "The Voxtral encoder output length must be divisible by "
                f"{self.downsample_factor}, got {hidden_states.shape[1]}."
            )
        hidden_states = hidden_states.reshape(
            hidden_states.shape[0],
            -1,
            hidden_states.shape[-1] * self.downsample_factor,
        )
        return self.linear_2(self.act(self.linear_1(hidden_states)))

    def get_output_lengths(self, input_lengths: torch.LongTensor) -> torch.LongTensor:
        # The two stride-2 causal convolutions downsample 100 Hz mel features to
        # 25 Hz, then the two-frame reshape produces the final 12.5 Hz tokens.
        return torch.div(
            input_lengths,
            4 * self.downsample_factor,
            rounding_mode="floor",
        )


@dataclass
@auto_docstring(
    custom_intro="""
    Output type for the audio-only StreamVAD Mistral + Qwen3.5 model.
    """
)
class StreamVADMistralQwen35CausalLMOutputWithPast(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    past_key_values: Cache | None = None
    hidden_states: tuple[torch.FloatTensor] | None = None
    attentions: tuple[torch.FloatTensor] | None = None


class StreamVADMistralQwen35ForConditionalGeneration(
    PreTrainedModel,
    GenerationMixin,
):
    """Qwen3.5 causal LM with Voxtral audio embeddings injected as tokens."""

    config_class = StreamVADMistralQwen35Config
    config: StreamVADMistralQwen35Config
    base_model_prefix = "model"
    input_modalities = ("audio", "text")
    main_input_name = "input_ids"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = True
    _is_stateful = True
    _no_split_modules = ["Qwen3_5DecoderLayer", "VoxtralRealtimeEncoder"]
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: StreamVADMistralQwen35Config):
        super().__init__(config)
        self.audio_tower = VoxtralRealtimeEncoder._from_config(config.audio_config)
        self.audio_adapter = StreamVADMistralQwen35AudioAdapter(config)
        self.model = Qwen3_5TextModel._from_config(config.text_config)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def get_audio_features(
        self,
        input_features: torch.FloatTensor,
        feature_attention_mask: torch.LongTensor | None = None,
        audio_feature_lengths: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        # 统计音频长度以及encoder以后的长度
        audio_feature_lengths, encoder_lengths = _resolve_audio_feature_lengths(
            input_features,
            feature_attention_mask,
            audio_feature_lengths,
            encoder_stride=4,
            adapter_downsample_factor=self.audio_adapter.downsample_factor,
        )
        # 组batch，保证每个batch的长度尽量接近，减少padding
        batches = _build_audio_feature_batches(
            audio_feature_lengths,
            max_batch_size=self.config.audio_conv_max_batch_size,
            max_padded_frames=self.config.audio_conv_max_padded_frames,
            min_padding_efficiency=self.config.audio_conv_min_padding_efficiency,
        )

        token_audio_list: list[torch.Tensor | None] = [
            None
        ] * audio_feature_lengths.numel()
        for batch in batches:
            indices = torch.tensor(
                batch.indices,
                dtype=torch.long,
                device=input_features.device,
            )
            batch_features = _gather_audio_feature_batch(
                input_features,
                audio_feature_lengths,
                batch,
            )
            batch_encoder_lengths = encoder_lengths.index_select(0, indices)
            max_encoder_length = batch.max_feature_length // 4
            encoder_attention_mask = (
                torch.arange(max_encoder_length, device=input_features.device).unsqueeze(0)
                < batch_encoder_lengths.unsqueeze(1)
            )
            audio_outputs = self.audio_tower(
                input_features=batch_features,
                attention_mask=encoder_attention_mask,
                return_dict=True,
                **kwargs,
            )
            batch_token_audio = self.audio_adapter(audio_outputs.last_hidden_state)
            batch_output_lengths = self.audio_adapter.get_output_lengths(
                audio_feature_lengths.index_select(0, indices)
            )
            for local_index, (original_index, output_length) in enumerate(
                zip(batch.indices, batch_output_lengths.tolist())
            ):
                token_audio_list[original_index] = batch_token_audio[
                    local_index, :output_length
                ]

        if any(output is None for output in token_audio_list):
            raise RuntimeError("An audio convolution batch did not produce every requested output.")
        token_audio = torch.cat(token_audio_list, dim=0)
        expected_lengths = self.audio_adapter.get_output_lengths(
            audio_feature_lengths
        )
        if token_audio.shape[0] != expected_lengths.sum().item():
            raise ValueError(
                "Audio feature length mismatch: adapter produced "
                f"{token_audio.shape[0]} tokens, expected "
                f"{expected_lengths.sum().item()}."
            )
        return BaseModelOutputWithPooling(last_hidden_state=token_audio)

    def get_streaming_audio_features(
        self,
        input_features: torch.FloatTensor,
        past_key_values: Cache | None = None,
        padding_cache=None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> VoxtralRealtimeEncoderOutput:
        audio_outputs = self.audio_tower(
            input_features=input_features,
            past_key_values=past_key_values,
            padding_cache=padding_cache,
            use_cache=True,
            use_padding_cache=True,
            return_dict=True,
            **kwargs,
        )
        return VoxtralRealtimeEncoderOutput(
            last_hidden_state=self.audio_adapter(
                audio_outputs.last_hidden_state
            ),
            past_key_values=audio_outputs.past_key_values,
            padding_cache=audio_outputs.padding_cache,
        )

    def get_audio_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor,
        audio_features: torch.FloatTensor,
    ) -> torch.BoolTensor:
        if input_ids is None:
            token_embedding = self.get_input_embeddings()(
                torch.tensor(
                    self.config.audio_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            audio_mask = (inputs_embeds == token_embedding).all(-1)
        else:
            audio_mask = input_ids == self.config.audio_token_id

        num_audio_tokens = audio_mask.sum()
        expanded_mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds)
        torch_compilable_check(
            inputs_embeds[expanded_mask].numel() == audio_features.numel(),
            "Audio features and audio placeholder tokens do not match: "
            f"tokens={num_audio_tokens}, features={audio_features.shape[0]}.",
        )
        return expanded_mask

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        audio_features: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> StreamVADMistralQwen35CausalLMOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Specify exactly one of input_ids or inputs_embeds."
            )
        if input_features is not None and audio_features is not None:
            raise ValueError(
                "Specify only one of input_features or audio_features."
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            ).last_hidden_state

        if audio_features is not None:
            audio_features = audio_features.to(
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            )
            audio_mask = self.get_audio_placeholder_mask(
                input_ids,
                inputs_embeds,
                audio_features,
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                audio_mask,
                audio_features,
            )

        outputs = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        return StreamVADMistralQwen35CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        input_features=None,
        audio_features=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            input_features=input_features,
            audio_features=audio_features,
            feature_attention_mask=feature_attention_mask,
            audio_feature_lengths=audio_feature_lengths,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        # audio_features is custom and is NOT in transformers'
        # MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL. The old cache_position[0]>0
        # guard also fails: generate() does not refresh a user-supplied
        # cache_position, so decode steps still saw the prompt-length tensor
        # starting at 0 and kept injecting audio into a 1-token step.
        if not is_first_iteration and use_cache:
            model_inputs["input_features"] = None
            model_inputs["audio_features"] = None
            model_inputs["feature_attention_mask"] = None
            model_inputs["audio_feature_lengths"] = None
        return model_inputs


# Compatibility aliases keep the copied scripts readable while all registered
# class/model names remain Qwen35-specific.
StreamVADMistralAudioAdapter = StreamVADMistralQwen35AudioAdapter
StreamVADMistralCausalLMOutputWithPast = (
    StreamVADMistralQwen35CausalLMOutputWithPast
)
StreamVADMistralForConditionalGeneration = (
    StreamVADMistralQwen35ForConditionalGeneration
)


__all__ = [
    "StreamVADMistralAudioAdapter",
    "StreamVADMistralCausalLMOutputWithPast",
    "StreamVADMistralForConditionalGeneration",
    "StreamVADMistralQwen35AudioAdapter",
    "StreamVADMistralQwen35CausalLMOutputWithPast",
    "StreamVADMistralQwen35ForConditionalGeneration",
]

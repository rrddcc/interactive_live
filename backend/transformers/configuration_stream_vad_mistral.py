# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Copyright 2025 Mistral AI and the HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.

"""Configuration for the audio-only StreamVAD Mistral + Qwen3.5 model."""

from transformers.configuration_utils import PreTrainedConfig

from .configuration_audio_encoder import VoxtralRealtimeEncoderConfig
from .configuration_llm import Qwen3_5TextConfig


class StreamVADMistralQwen35Config(PreTrainedConfig):
    """Compose the Voxtral realtime audio encoder and Qwen3.5 text decoder."""

    model_type = "stream_vad_25hz_mistral_125hz_qwen35"
    attribute_map = {"audio_token_id": "audio_token_index"}
    sub_configs = {
        "audio_config": VoxtralRealtimeEncoderConfig,
        "text_config": Qwen3_5TextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        audio_config=None,
        text_config=None,
        # The official Qwen3.5 tokenizer currently ends at 248076. The
        # conversion adds <|AUDIO|>, <|audio_bos|>, and <|audio_eos|> in this
        # order. weight_transfer.py always derives the actual IDs from the
        # tokenizer and overrides these defaults.
        audio_token_index=248077,
        audio_start_token_id=248078,
        audio_end_token_id=248079,
        initializer_range=0.02,
        tie_word_embeddings=False,
        audio_adapter_downsample_factor=2,
        projector_hidden_act="gelu",
        audio_tokens_per_chunk=None,
        audio_conv_max_batch_size=256,
        audio_conv_max_padded_frames=262144,
        audio_conv_min_padding_efficiency=0.75,
        **kwargs,
    ):
        if isinstance(audio_config, dict):
            audio_config = VoxtralRealtimeEncoderConfig(**audio_config)
        elif audio_config is None:
            audio_config = VoxtralRealtimeEncoderConfig()
        self.audio_config = audio_config

        if isinstance(text_config, dict):
            text_config = Qwen3_5TextConfig(**text_config)
        elif text_config is None:
            text_config = Qwen3_5TextConfig()
        self.text_config = text_config

        if audio_adapter_downsample_factor != 2:
            raise ValueError(
                "Only audio_adapter_downsample_factor=2 is supported; this "
                "converts the 25 Hz audio encoder output to 12.5 Hz."
            )
        if audio_tokens_per_chunk is not None and (
            isinstance(audio_tokens_per_chunk, bool)
            or not isinstance(audio_tokens_per_chunk, int)
            or audio_tokens_per_chunk <= 0
        ):
            raise ValueError(
                "audio_tokens_per_chunk must be None or a positive integer, "
                f"got {audio_tokens_per_chunk!r}."
            )
        if (
            isinstance(audio_conv_max_batch_size, bool)
            or not isinstance(audio_conv_max_batch_size, int)
            or audio_conv_max_batch_size <= 0
        ):
            raise ValueError(
                "audio_conv_max_batch_size must be a positive integer, "
                f"got {audio_conv_max_batch_size!r}."
            )
        if (
            isinstance(audio_conv_max_padded_frames, bool)
            or not isinstance(audio_conv_max_padded_frames, int)
            or audio_conv_max_padded_frames <= 0
        ):
            raise ValueError(
                "audio_conv_max_padded_frames must be a positive integer, "
                f"got {audio_conv_max_padded_frames!r}."
            )
        if (
            isinstance(audio_conv_min_padding_efficiency, bool)
            or not isinstance(audio_conv_min_padding_efficiency, (int, float))
            or not 0 < audio_conv_min_padding_efficiency <= 1
        ):
            raise ValueError(
                "audio_conv_min_padding_efficiency must be in (0, 1], "
                f"got {audio_conv_min_padding_efficiency!r}."
            )

        self.audio_token_index = audio_token_index
        self.audio_start_token_id = audio_start_token_id
        self.audio_end_token_id = audio_end_token_id
        self.initializer_range = initializer_range
        self.tie_word_embeddings = tie_word_embeddings
        self.audio_adapter_downsample_factor = audio_adapter_downsample_factor
        self.projector_hidden_act = projector_hidden_act
        self.audio_tokens_per_chunk = audio_tokens_per_chunk
        self.audio_conv_max_batch_size = audio_conv_max_batch_size
        self.audio_conv_max_padded_frames = audio_conv_max_padded_frames
        self.audio_conv_min_padding_efficiency = float(
            audio_conv_min_padding_efficiency
        )
        super().__init__(**kwargs)

    def get_text_config(self, decoder=False):
        return self.text_config


# Backward-compatible import alias inside the copied directory. Checkpoints
# and AutoConfig registration always use the Qwen35-specific class/model_type.
StreamVADMistralConfig = StreamVADMistralQwen35Config


__all__ = ["StreamVADMistralConfig", "StreamVADMistralQwen35Config"]

# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# The audio processing and streaming implementation is copied from the
# StreamVADMistral Qwen2.5-Omni processor and pruned to its audio-only path.
# Only the tokenizer is changed to Qwen3.5.

"""Qwen3.5 tokenizer plus the StreamVADMistral Voxtral audio processor."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from transformers.tokenization_utils_base import (
    AudioInput,
    PreTokenizedInput,
    TextInput,
)

from .feature_extraction_stream_vad_mistral import (
    StreamVADMistralFeatureExtractor,
)


AUDIO_TOKEN = "<|AUDIO|>"
AUDIO_BOS_TOKEN = "<|audio_bos|>"
AUDIO_EOS_TOKEN = "<|audio_eos|>"
AUDIO_SPECIAL_TOKENS = (AUDIO_TOKEN, AUDIO_BOS_TOKEN, AUDIO_EOS_TOKEN)


@dataclass
class _StreamingAudioState:
    audio_tokens_per_chunk: int | None
    waveform: np.ndarray
    waveform_chunks: list[np.ndarray] | None = None
    waveform_start_sample: int = 0
    received_samples: int = 0
    next_chunk_index: int = 0
    total_chunks: int | None = None
    final_received: bool = False
    final_padding_applied: bool = False
    stream_finished: bool = False


class StreamVADMistralQwen35ProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "text_kwargs": {
            "padding": False,
            "padding_side": "left",
        },
        "audio_kwargs": {
            "sampling_rate": 16000,
            "padding": "longest",
            "truncation": False,
            "return_attention_mask": True,
        },
    }


class StreamVADMistralQwen35Processor(ProcessorMixin):
    """Audio-only copy of StreamVADMistralProcessor with a Qwen3.5 tokenizer."""

    valid_processor_kwargs = StreamVADMistralQwen35ProcessorKwargs
    audio_adapter_downsample_factor = 2
    audio_encoder_stride = 4

    def __init__(
        self,
        feature_extractor=None,
        tokenizer=None,
        chat_template=None,
        audio_token=AUDIO_TOKEN,
        audio_bos_token=AUDIO_BOS_TOKEN,
        audio_eos_token=AUDIO_EOS_TOKEN,
        audio_tokens_per_chunk=None,
    ):
        super().__init__(
            feature_extractor,
            tokenizer,
            chat_template=chat_template,
        )
        if self.feature_extractor.__class__.__name__ != (
            "StreamVADMistralFeatureExtractor"
        ):
            raise TypeError(
                "feature_extractor must be StreamVADMistralFeatureExtractor, "
                f"got {type(self.feature_extractor).__name__}."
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
        self.audio_token = audio_token
        self.audio_bos_token = audio_bos_token
        self.audio_eos_token = audio_eos_token
        self.audio_tokens_per_chunk = audio_tokens_per_chunk
        self._audio_stream_state: _StreamingAudioState | None = None

    # Compatibility aliases used by the first Qwen3.5 inference implementation.
    @property
    def audio_start_token(self) -> str:
        return self.audio_bos_token

    @property
    def audio_end_token(self) -> str:
        return self.audio_eos_token

    @property
    def audio_feature_downsample_factor(self) -> int:
        return self.audio_encoder_stride * self.audio_adapter_downsample_factor

    @property
    def audio_stream_finished(self) -> bool:
        state = getattr(self, "_audio_stream_state", None)
        return bool(state is not None and state.stream_finished)

    def start_audio_stream(
        self,
        model_config,
        audio_tokens_per_step: int | None = None,
    ) -> None:
        """Start one stateful waveform stream using the model's saved chunk config."""
        audio_tokens_per_chunk = (
            getattr(model_config, "audio_tokens_per_chunk", None)
            if audio_tokens_per_step is None
            else audio_tokens_per_step
        )
        if audio_tokens_per_chunk is not None and (
            isinstance(audio_tokens_per_chunk, bool)
            or not isinstance(audio_tokens_per_chunk, int)
            or audio_tokens_per_chunk <= 0
        ):
            raise ValueError(
                "model_config.audio_tokens_per_chunk must be None or a positive "
                f"integer, got {audio_tokens_per_chunk!r}."
            )
        self._audio_stream_state = _StreamingAudioState(
            audio_tokens_per_chunk=audio_tokens_per_chunk,
            waveform=np.empty(0, dtype=np.float32),
        )

    def reset_audio_stream(self) -> None:
        """Discard all waveform/frontend state for the current stream."""
        self._audio_stream_state = None

    def _normalize_stream_audio_chunk(self, audio_chunk) -> np.ndarray:
        audio_batch = self._as_audio_batch(audio_chunk)
        if len(audio_batch) != 1:
            raise ValueError(
                "Streaming audio accepts exactly one mono waveform per call, "
                f"got a batch of {len(audio_batch)}."
            )
        waveform = audio_batch[0]
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().numpy()
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim != 1:
            raise ValueError(
                "Each streaming audio chunk must be mono with shape (num_samples,), "
                f"got {waveform.shape}."
            )
        return np.ascontiguousarray(waveform)

    def _stream_audio_kwargs(self) -> dict:
        return {
            "sampling_rate": int(self.feature_extractor.sampling_rate),
            "padding": "longest",
            "truncation": False,
            "return_attention_mask": True,
        }

    def _prepare_streaming_audio_inputs(
        self,
        waveform: np.ndarray,
        *,
        center: bool,
        audio_token_count: int | None,
    ) -> BatchFeature:
        """Reuse the regular audio preparation path for one stable window."""
        audio_inputs, feature_lengths = self._prepare_audio_inputs(
            waveform,
            self._stream_audio_kwargs(),
            center=center,
        )
        # Streaming inference feeds this single item directly to the audio
        # encoder, so physically discard the incomplete adapter group already
        # excluded by feature_attention_mask. The regular batched path instead
        # relies on the model to slice each item by its mask.
        feature_length = int(feature_lengths[0].item())
        audio_inputs["input_features"] = audio_inputs["input_features"][
            ..., :feature_length
        ]
        audio_inputs["feature_attention_mask"] = audio_inputs[
            "feature_attention_mask"
        ][..., :feature_length]
        actual_token_count = int(
            self.get_audio_token_lengths(feature_lengths)[0].item()
        )
        if audio_token_count is not None and actual_token_count != audio_token_count:
            raise RuntimeError(
                "Streaming frontend produced an unexpected number of audio "
                f"tokens: expected {audio_token_count}, got "
                f"{actual_token_count}."
            )
        return BatchFeature(
            data=audio_inputs,
            tensor_type="pt",
        )

    def _finalize_fixed_stream(self, state: _StreamingAudioState) -> None:
        if state.final_padding_applied:
            return
        if state.received_samples <= 0:
            raise ValueError("The streaming audio waveform is empty.")
        tokens_per_chunk = int(state.audio_tokens_per_chunk)
        step_samples = (
            tokens_per_chunk
            * self.audio_feature_downsample_factor
            * int(self.feature_extractor.hop_length)
        )
        state.total_chunks = math.ceil(state.received_samples / step_samples)
        padded_samples = state.total_chunks * step_samples
        if padded_samples > state.received_samples:
            state.waveform = np.pad(
                state.waveform,
                (0, padded_samples - state.received_samples),
            )
        # A centered full-waveform STFT reflects across the final sample. Keep
        # that exact boundary behavior while continuation chunks use center=False.
        state.waveform = np.pad(
            state.waveform,
            (0, int(self.feature_extractor.win_length) // 2),
            mode="reflect",
        )
        state.final_padding_applied = True

    def _process_fixed_audio_chunk(
        self,
        state: _StreamingAudioState,
    ) -> BatchFeature | None:
        tokens_per_chunk = int(state.audio_tokens_per_chunk)
        hop_length = int(self.feature_extractor.hop_length)
        win_length = int(self.feature_extractor.win_length)
        mel_frames_per_chunk = tokens_per_chunk * self.audio_feature_downsample_factor
        step_samples = mel_frames_per_chunk * hop_length
        chunk_index = state.next_chunk_index

        if state.total_chunks is not None and chunk_index >= state.total_chunks:
            state.stream_finished = True
            return None

        if chunk_index == 0:
            window_start = 0
            window_size = (mel_frames_per_chunk - 1) * hop_length + win_length // 2
            center = True
        else:
            window_start = chunk_index * step_samples - win_length // 2
            window_size = step_samples + win_length
            center = False
        window_end = window_start + window_size

        available_samples = state.waveform_start_sample + state.waveform.size
        if not state.final_padding_applied:
            available_samples = state.received_samples
        if window_end > available_samples:
            return None

        local_window_start = window_start - state.waveform_start_sample
        if local_window_start < 0:
            raise RuntimeError(
                "The streaming waveform buffer discarded samples that are still "
                "required by the next feature window."
            )

        is_last_chunk = bool(
            state.total_chunks is not None and chunk_index == state.total_chunks - 1
        )
        output = self._prepare_streaming_audio_inputs(
            state.waveform[
                local_window_start : local_window_start + window_size
            ],
            center=center,
            audio_token_count=tokens_per_chunk,
        )
        state.next_chunk_index += 1
        if is_last_chunk:
            state.stream_finished = True
            state.waveform = np.empty(0, dtype=np.float32)
            state.waveform_start_sample = window_end
        else:
            next_window_start = max(
                0,
                state.next_chunk_index * step_samples - win_length // 2,
            )
            discard_samples = next_window_start - state.waveform_start_sample
            if discard_samples > 0:
                # Copy the short retained tail so it does not keep the previous
                # allocation alive. The buffer now stays bounded by roughly one
                # model chunk plus the STFT overlap.
                state.waveform = state.waveform[discard_samples:].copy()
                state.waveform_start_sample = next_window_start
        return output

    def process_audio_chunk(
        self,
        audio_chunk=None,
        *,
        is_final: bool = False,
    ) -> BatchFeature | None:
        """Append waveform data and return at most one inference-ready unit.

        Passing ``audio_chunk=None`` drains already buffered data without
        appending samples. Once ``is_final=True`` is observed, no more waveform
        samples may be appended, but repeated empty calls can drain fixed-size
        outputs one at a time.
        """
        state = getattr(self, "_audio_stream_state", None)
        if state is None:
            raise RuntimeError(
                "No audio stream is active. Call start_audio_stream(model_config) first."
            )
        if state.stream_finished:
            if audio_chunk is not None:
                normalized = self._normalize_stream_audio_chunk(audio_chunk)
                if normalized.size:
                    raise RuntimeError("The audio stream is already finished.")
            return None
        if state.final_received and audio_chunk is not None:
            normalized = self._normalize_stream_audio_chunk(audio_chunk)
            if normalized.size:
                raise RuntimeError(
                    "Cannot append waveform samples after is_final=True."
                )

        if audio_chunk is not None:
            normalized = self._normalize_stream_audio_chunk(audio_chunk)
            if normalized.size:
                if state.audio_tokens_per_chunk is None:
                    if state.waveform_chunks is None:
                        state.waveform_chunks = []
                    state.waveform_chunks.append(normalized)
                else:
                    state.waveform = np.concatenate(
                        (state.waveform, normalized),
                    )
                state.received_samples += normalized.size

        if is_final:
            state.final_received = True

        if state.audio_tokens_per_chunk is None:
            if not state.final_received:
                return None
            if state.received_samples <= 0:
                raise ValueError("The streaming audio waveform is empty.")
            waveform_chunks = state.waveform_chunks or []
            state.waveform = (
                waveform_chunks[0]
                if len(waveform_chunks) == 1
                else np.concatenate(waveform_chunks)
            )
            state.waveform_chunks = None
            output = self._prepare_streaming_audio_inputs(
                state.waveform,
                center=True,
                audio_token_count=None,
            )
            state.next_chunk_index = 1
            state.total_chunks = 1
            state.stream_finished = True
            return output

        if state.final_received:
            self._finalize_fixed_stream(state)
        return self._process_fixed_audio_chunk(state)

    @staticmethod
    def _as_audio_batch(audio) -> list:
        if isinstance(audio, torch.Tensor):
            if audio.ndim == 1:
                return [audio]
            return list(audio)
        if isinstance(audio, np.ndarray):
            if audio.ndim == 1:
                return [audio]
            return list(audio)
        if isinstance(audio, (list, tuple)):
            if not audio:
                raise ValueError("audio must contain at least one waveform.")
            if np.isscalar(audio[0]):
                return [audio]
            return list(audio)
        raise TypeError(
            "audio must be a NumPy array, PyTorch tensor, list of samples, or batch of waveforms."
        )

    def _get_raw_audio_lengths(
        self,
        audio,
        *,
        center: bool,
        truncation: bool,
        max_length: int | None,
    ) -> torch.LongTensor:
        sample_lengths = []
        for index, waveform in enumerate(self._as_audio_batch(audio)):
            shape = getattr(waveform, "shape", None)
            if shape is None:
                length = len(waveform)
            elif len(shape) == 1:
                length = shape[0]
            elif len(shape) == 2:
                length = shape[0]
            else:
                raise ValueError(
                    f"audio[{index}] must be mono or multi-channel audio, got shape {tuple(shape)}."
                )
            if truncation and max_length is not None:
                length = min(length, max_length)
            if center:
                feature_length = length // self.feature_extractor.hop_length
            else:
                feature_length = max(
                    0,
                    (length - self.feature_extractor.n_fft)
                    // self.feature_extractor.hop_length,
                )
            sample_lengths.append(feature_length)
        return torch.tensor(sample_lengths, dtype=torch.long)

    def align_audio_feature_lengths(
        self,
        feature_lengths: torch.LongTensor,
    ) -> torch.LongTensor:
        """Drop an incomplete final 80 ms group required by the encoder and adapter."""
        factor = self.audio_feature_downsample_factor
        return torch.div(feature_lengths, factor, rounding_mode="floor") * factor

    def get_audio_token_lengths(
        self,
        feature_lengths: torch.LongTensor,
    ) -> torch.LongTensor:
        return torch.div(
            feature_lengths,
            self.audio_feature_downsample_factor,
            rounding_mode="floor",
        )

    def _prepare_audio_inputs(
        self,
        audio,
        audio_kwargs: dict,
        *,
        center: bool,
    ) -> tuple[dict, torch.LongTensor]:
        truncation = bool(audio_kwargs.get("truncation", False))
        max_length = audio_kwargs.get("max_length")
        raw_feature_lengths = self._get_raw_audio_lengths(
            audio,
            center=center,
            truncation=truncation,
            max_length=max_length,
        )
        feature_lengths = self.align_audio_feature_lengths(raw_feature_lengths)
        invalid = (feature_lengths <= 0).nonzero(as_tuple=False).flatten()
        if invalid.numel():
            raise ValueError(
                f"Audio items {invalid.tolist()} are too short to produce one model audio token. "
                f"Each item must yield at least {self.audio_feature_downsample_factor} "
                "Voxtral Mel frames."
            )

        extractor_kwargs = dict(audio_kwargs)
        extractor_kwargs["return_attention_mask"] = False
        audio_inputs = self.feature_extractor(
            audio,
            center=center,
            **extractor_kwargs,
        )
        input_features = audio_inputs["input_features"]
        if not isinstance(input_features, torch.Tensor):
            input_features = torch.as_tensor(input_features)
            audio_inputs["input_features"] = input_features

        feature_width = input_features.shape[-1]
        if int(feature_lengths.max()) > feature_width:
            raise ValueError(
                "The computed valid audio length exceeds the extracted feature width: "
                f"length={int(feature_lengths.max())}, width={feature_width}."
            )
        positions = torch.arange(feature_width).unsqueeze(0)
        feature_attention_mask = positions < feature_lengths.unsqueeze(1)
        audio_inputs["feature_attention_mask"] = feature_attention_mask.to(
            input_features.device
        )
        audio_inputs.pop("attention_mask", None)
        return dict(audio_inputs), feature_lengths


    def _replace_audio_placeholders(
        self,
        text: list[str],
        audio_token_lengths: list[int],
    ) -> list[str]:
        lengths = list(audio_token_lengths)
        length_index = 0
        processed = []
        for sample in text:
            count = sample.count("<audio>")
            if count:
                sample = sample.replace(
                    "<audio>",
                    self.audio_bos_token + self.audio_token + self.audio_eos_token,
                )
            else:
                count = sample.count(self.audio_token)

            if self.audio_tokens_per_chunk is None:
                if length_index + count > len(lengths):
                    raise ValueError(
                        "There are more audio placeholders than audio inputs."
                    )
                replacement_lengths = lengths[
                    length_index : length_index + count
                ]
                length_index += count
            else:
                replacement_lengths = [self.audio_tokens_per_chunk] * count

            for token_length in replacement_lengths:
                # Match Qwen2.5-Omni: BOS/EOS delimit the audio segment and
                # only the middle feature placeholder is length-expanded.
                sample = sample.replace(
                    self.audio_token,
                    "<|audio_placeholder|>" * int(token_length),
                    1,
                )
            sample = sample.replace("<|audio_placeholder|>", self.audio_token)
            processed.append(sample)

        if self.audio_tokens_per_chunk is None and length_index != len(lengths):
            raise ValueError(
                "There are more audio inputs than audio placeholders: "
                f"used={length_index}, inputs={len(lengths)}."
            )
        if self.audio_tokens_per_chunk is not None:
            expected = sum(sample.count(self.audio_token) for sample in processed)
            actual = sum(lengths)
            if expected != actual:
                raise ValueError(
                    "Fixed audio placeholders and extracted audio features do "
                    f"not match: placeholders={expected}, features={actual}."
                )
        return processed

    def __call__(
        self,
        text: TextInput
        | PreTokenizedInput
        | list[TextInput]
        | list[PreTokenizedInput]
        | None = None,
        audio: AudioInput | None = None,
        is_streaming: bool = False,
        is_first_audio_chunk: bool = True,
        **kwargs: Unpack[StreamVADMistralQwen35ProcessorKwargs],
    ) -> BatchFeature:
        if not is_streaming and not is_first_audio_chunk:
            raise ValueError(
                "In non-streaming mode, is_first_audio_chunk must be True."
            )
        if text is None and audio is None:
            raise ValueError("You need to specify text or audio input.")

        output_kwargs = self._merge_kwargs(
            StreamVADMistralQwen35ProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        if audio is not None:
            center = output_kwargs["audio_kwargs"].pop(
                "center",
                is_first_audio_chunk,
            )
            audio_inputs, audio_feature_lengths = self._prepare_audio_inputs(
                audio,
                output_kwargs["audio_kwargs"],
                center=center,
            )
            audio_inputs["audio_feature_lengths"] = audio_feature_lengths
            audio_token_lengths = self.get_audio_token_lengths(
                audio_feature_lengths
            ).tolist()
        else:
            audio_inputs = {}
            audio_token_lengths = []

        if text is None:
            return BatchFeature(
                data=audio_inputs,
                tensor_type=kwargs.get("return_tensors"),
            )

        if not isinstance(text, list):
            text = [text]
        if audio is not None:
            text = self._replace_audio_placeholders(
                text,
                audio_token_lengths,
            )
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])
        return BatchFeature(
            data={**text_inputs, **audio_inputs},
            tensor_type=kwargs.get("return_tensors"),
        )

    def post_process_image_text_to_text(
        self,
        generated_outputs,
        skip_special_tokens=True,
        **kwargs,
    ):
        if isinstance(generated_outputs, (tuple, list)) and not isinstance(
            generated_outputs,
            torch.Tensor,
        ):
            generated_outputs = generated_outputs[0]
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            **kwargs,
        )

    def post_process_multimodal_output(
        self,
        generated_outputs,
        skip_special_tokens=True,
        generation_mode=None,
        **kwargs,
    ):
        if generation_mode not in (None, "text"):
            raise ValueError(
                f"{self.__class__.__name__} only supports text generation, "
                f"got generation_mode={generation_mode!r}."
            )
        return self.post_process_image_text_to_text(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            **kwargs,
        )

    @property
    def model_input_names(self):
        return list(
            dict.fromkeys(
                self.tokenizer.model_input_names
                + self.feature_extractor.model_input_names
                + ["feature_attention_mask", "audio_feature_lengths"]
            )
        )


StreamVADMistralQwen35Processor.register_for_auto_class("AutoProcessor")

# Compatibility aliases for copied scripts.
StreamVADMistralProcessor = StreamVADMistralQwen35Processor
StreamVADMistralProcessorKwargs = StreamVADMistralQwen35ProcessorKwargs


__all__ = [
    "AUDIO_BOS_TOKEN",
    "AUDIO_EOS_TOKEN",
    "AUDIO_SPECIAL_TOKENS",
    "AUDIO_TOKEN",
    "StreamVADMistralProcessor",
    "StreamVADMistralProcessorKwargs",
    "StreamVADMistralQwen35Processor",
    "StreamVADMistralQwen35ProcessorKwargs",
]

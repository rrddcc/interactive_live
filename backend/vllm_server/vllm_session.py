# coding:utf-8
# 
from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from backend.transformers import modeling_audio_encoder
from backend.transformers.configuration_stream_vad_mistral import (
    StreamVADMistralQwen35Config,
)
from backend.transformers.modeling_stream_vad_mistral import (
    StreamVADMistralQwen35AudioAdapter,
)
from backend.transformers.processing_stream_vad_mistral import (
    StreamVADMistralQwen35Processor,
)

NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"


def _accept_legacy_cache_position(mask_function):
    """Bridge the copied encoder to the Transformers version used by vLLM."""
    if "cache_position" in inspect.signature(mask_function).parameters:
        return mask_function

    def wrapped_mask_function(*args, cache_position=None, **kwargs):
        del cache_position
        return mask_function(*args, **kwargs)

    return wrapped_mask_function


# 训练侧的 encoder 仍把 cache_position 传给 mask；当前是从position_ids 推导
modeling_audio_encoder.create_causal_mask = _accept_legacy_cache_position(
    modeling_audio_encoder.create_causal_mask
)
modeling_audio_encoder.create_sliding_window_causal_mask = _accept_legacy_cache_position(
    modeling_audio_encoder.create_sliding_window_causal_mask
)
VoxtralRealtimeEncoder = modeling_audio_encoder.VoxtralRealtimeEncoder


@dataclass
class StreamVADAudioState:
    """这个 WebSocket 自己的音频 cache，不和别的连接共享。"""
    past_key_values: Any = None
    padding_cache: Any = None


class StreamVADAudioFrontend(nn.Module):
    """只加载 audio tower 和 adapter。"""
    def __init__(
        self,
        config: StreamVADMistralQwen35Config,
        *,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.config = config

        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            self.audio_tower = VoxtralRealtimeEncoder._from_config(config.audio_config)
            self.audio_adapter = StreamVADMistralQwen35AudioAdapter(config)
        finally:
            torch.set_default_dtype(previous_dtype)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> StreamVADAudioFrontend:
        model_path = Path(model_path)
        config = StreamVADMistralQwen35Config.from_pretrained(
            model_path,
            local_files_only=True,
        )
        frontend = cls(config, dtype=dtype)
        frontend._load_audio_weights(model_path)
        return frontend.to(device=device, dtype=dtype).eval()

    @staticmethod
    def _checkpoint_files(model_path: Path) -> list[Path]:
        index_path = model_path / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text())
            filenames = sorted(set(index["weight_map"].values()))
            return [model_path / filename for filename in filenames]

        single_file = model_path / "model.safetensors"
        if single_file.is_file():
            return [single_file]
        raise FileNotFoundError(
            f"No safetensors checkpoint was found under {model_path}"
        )

    def _load_audio_weights(self, model_path: Path) -> None:
        parameters = dict(self.named_parameters())
        expected = set(parameters)
        loaded: set[str] = set()

        with torch.no_grad():
            for checkpoint_file in self._checkpoint_files(model_path):
                with safe_open(checkpoint_file, framework="pt", device="cpu") as checkpoint:
                    for name in checkpoint.keys():  # noqa: SIM118 - safe_open is not iterable
                        if not name.startswith(("audio_tower.", "audio_adapter.")):
                            continue
                        parameter = parameters.get(name)
                        if parameter is None:
                            raise KeyError(
                                f"Unexpected audio checkpoint weight {name!r}"
                            )
                        parameter.copy_(checkpoint.get_tensor(name).to(parameter.dtype))
                        loaded.add(name)

        missing = expected - loaded
        if missing:
            raise RuntimeError(
                "Audio checkpoint is missing weights: " + ", ".join(sorted(missing))
            )

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.inference_mode()
    def encode(
        self,
        inputs: BatchFeature,
        state: StreamVADAudioState,
    ) -> torch.Tensor:
        """编码一段续写音频，并写回这个 session 的 cache。"""
        outputs = self.audio_tower(
            input_features=inputs.input_features.to(
                device=self.device,
                dtype=self.dtype,
            ),
            past_key_values=state.past_key_values,
            padding_cache=state.padding_cache,
            use_cache=True,
            use_padding_cache=True,
            return_dict=True,
        )
        state.past_key_values = outputs.past_key_values
        state.padding_cache = outputs.padding_cache

        embeddings = self.audio_adapter(outputs.last_hidden_state)
        if embeddings.ndim == 3:
            if embeddings.shape[0] != 1:
                raise ValueError(
                    "Streaming audio encoding requires batch size 1, got "
                    f"{embeddings.shape[0]}"
                )
            embeddings = embeddings.squeeze(0)
        if embeddings.ndim != 2:
            raise ValueError(
                "Audio embeddings must be [tokens, hidden_size], got "
                f"{tuple(embeddings.shape)}"
            )
        return embeddings.detach().cpu()


def strip_non_thinking_prefix(prompt: str) -> str:
    """训练数据没有空 think 块，去掉 Qwen3.5 enable_thinking=False 带上的前缀。"""
    if not prompt.endswith(NON_THINKING_PREFIX):
        raise RuntimeError(
            f"Qwen3.5非思考提示未以{NON_THINKING_PREFIX!r}结尾，tokenizer模板可能已变化"
        )
    return prompt[: -len(NON_THINKING_PREFIX)]


def build_audio_turn_ids(
    processor: StreamVADMistralQwen35Processor,
    *,
    audio_token_count: int,
    system_prompt: str | None,
    first_turn: bool,
) -> list[int]:
    """一个音频轮的 token id。首轮走 chat template，之后用固定前缀续写。"""
    if first_turn:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": "<audio>"})
        prompt = processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt = strip_non_thinking_prefix(prompt)
        generic_placeholder_count = prompt.count("<audio>")
        if generic_placeholder_count:
            if generic_placeholder_count != 1:
                raise ValueError(
                    "The rendered prompt must contain exactly one <audio> tag, "
                    f"found {generic_placeholder_count}."
                )
            prompt = prompt.replace(
                "<audio>",
                processor.audio_bos_token
                + processor.audio_token
                + processor.audio_eos_token,
                1,
            )
    else:
        prompt = (
            "\n<|im_start|>user\n"
            f"{processor.audio_bos_token}{processor.audio_token}{processor.audio_eos_token}"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    placeholder_count = prompt.count(processor.audio_token)
    if placeholder_count != 1:
        raise ValueError(
            "The rendered prompt must contain exactly one audio placeholder, "
            f"found {placeholder_count}."
        )
    prompt = prompt.replace(
        processor.audio_token,
        processor.audio_token * int(audio_token_count),
        1,
    )
    return processor.tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].tolist()


def audio_chunk_num_samples(
    processor: StreamVADMistralQwen35Processor,
    config: StreamVADMistralQwen35Config,
) -> int:
    """一个模型音频 chunk 对应多少个波形采样点。"""
    audio_tokens_per_chunk = getattr(config, "audio_tokens_per_chunk", None)
    if (
        isinstance(audio_tokens_per_chunk, bool)
        or not isinstance(audio_tokens_per_chunk, int)
        or audio_tokens_per_chunk <= 0
    ):
        raise RuntimeError(
            "vLLM实时推理要求config.audio_tokens_per_chunk为正整数，"
            f"实际为{audio_tokens_per_chunk!r}"
        )
    return (
        int(audio_tokens_per_chunk)
        * int(processor.audio_feature_downsample_factor)
        * int(processor.feature_extractor.hop_length)
    )


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str
    prefill_ms: float | None = None
    inference_ms: float | None = None


@dataclass
class _EngineStep:
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    audio_embeddings: torch.Tensor | None = None
    started_at: float = field(default_factory=time.perf_counter)
    completed: asyncio.Event = field(default_factory=asyncio.Event)
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    error: BaseException | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None

    def to_streaming_input(self) -> StreamingInput:
        prompt = TokensPrompt(prompt_token_ids=self.prompt_token_ids)
        if self.audio_embeddings is not None:
            prompt["multi_modal_data"] = {"audio": [self.audio_embeddings]}
        return StreamingInput(prompt=prompt, sampling_params=self.sampling_params)


class VLLMStreamSession:
    """一条不结束的 vLLM 请求，外加这个连接自己的音频 cache。

    音频 token 只走编码器。凑满一个模型 chunk 时才把攒好的 embedding 和本轮
    prompt 作为同一次 StreamingInput 提交，避免每个 80ms token 都做一次空解码。
    采样结果的最后一个 token（若不是 eos 再补一个 eos）会拼到下一轮 prompt
    前面，用来延续 Qwen3.5 的 cache。
    """

    def __init__(
        self,
        *,
        engine: AsyncLLM,
        audio_frontend: StreamVADAudioFrontend,
        processor: StreamVADMistralQwen35Processor,
        audio_lock: asyncio.Lock,
        system_prompt: str | None,
        max_new_tokens: int,
    ) -> None:
        self.engine = engine
        self.audio_frontend = audio_frontend
        self.processor = processor
        self.audio_lock = audio_lock
        self.system_prompt = system_prompt or None
        self.max_new_tokens = max_new_tokens
        self.request_id = f"stream-vad-{uuid.uuid4().hex}"
        self.audio_tokens_per_chunk = int(audio_frontend.config.audio_tokens_per_chunk)

        self.audio_state = StreamVADAudioState()
        self.pending_ids: list[int] = []
        self.buffered_tokens = 0
        self._audio_embeddings: list[torch.Tensor] = []
        self.first_turn = True

        self.eos_token_id = int(processor.tokenizer.eos_token_id)
        self._input_queue: asyncio.Queue[_EngineStep | None] = asyncio.Queue()
        self._active_step: _EngineStep | None = None
        self._engine_task: asyncio.Task | None = None
        self._engine_error: BaseException | None = None

    def _sampling_params(
        self,
        *,
        max_tokens: int,
        ignore_eos: bool = False,
    ) -> SamplingParams:
        return SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            stop_token_ids=None if ignore_eos else [self.eos_token_id],
            detokenize=False,
            skip_special_tokens=False,
            output_kind=RequestOutputKind.DELTA,
            stream_interval=1,
        )

    def _ensure_started(self) -> None:
        if self._engine_error is not None:
            raise RuntimeError(
                f"The vLLM streaming request has failed: {self._engine_error}"
            ) from self._engine_error
        if self._engine_task is None:
            self._engine_task = asyncio.create_task(self._run_engine())

    async def _input_stream(self) -> AsyncGenerator[StreamingInput, None]:
        """一次只交出一个 step，等它的 token 收齐再交出下一个。"""
        while True:
            step = await self._input_queue.get()
            if step is None:
                return
            self._active_step = step
            yield step.to_streaming_input()
            await step.completed.wait()
            self._active_step = None

    async def _run_engine(self) -> None:
        base_params = self._sampling_params(max_tokens=1, ignore_eos=True)
        try:
            outputs = self.engine.generate(
                prompt=self._input_stream(),
                sampling_params=base_params,
                request_id=self.request_id,
            )
            async for request_output in outputs:
                if not request_output.outputs:
                    continue
                step = self._active_step
                if step is None:
                    raise RuntimeError("vLLM produced output without an active step")
                completion = request_output.outputs[0]
                self._consume_tokens(step, completion.token_ids)
                if completion.finish_reason is not None:
                    step.finish_reason = str(completion.finish_reason)
                    step.completed.set()
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._engine_error = error
            pending_steps = []
            if self._active_step is not None:
                pending_steps.append(self._active_step)
            while True:
                try:
                    queued = self._input_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if queued is not None:
                    pending_steps.append(queued)
            for step in pending_steps:
                step.error = error
                step.completed.set()
            raise

    def _consume_tokens(
        self,
        step: _EngineStep,
        token_ids: list[int] | tuple[int, ...],
    ) -> None:
        """先攒 token id，这一 step 结束再一次性 decode。"""
        now = time.perf_counter()
        if step.first_token_at is None and token_ids:
            step.first_token_at = now
        for token_id in token_ids:
            step.token_ids.append(int(token_id))
        if token_ids:
            step.last_token_at = time.perf_counter()

    async def _submit(self, step: _EngineStep) -> _EngineStep:
        self._ensure_started()
        await self._input_queue.put(step)
        await step.completed.wait()
        if step.error is not None:
            raise step.error
        return step

    async def _encode_audio(self, inputs: BatchFeature) -> torch.Tensor:
        async with self.audio_lock:
            embeddings = await asyncio.to_thread(
                self.audio_frontend.encode,
                inputs,
                self.audio_state,
            )
        feature_length = inputs.feature_attention_mask.sum(dim=1)
        expected = int(self.processor.get_audio_token_lengths(feature_length).item())
        if embeddings.shape[0] != expected:
            raise RuntimeError(
                "Audio frontend token mismatch: "
                f"embeddings={embeddings.shape[0]}, expected={expected}"
            )
        return embeddings

    def _prepend_pending(self, input_ids: list[int]) -> list[int]:
        if not self.pending_ids:
            return input_ids
        result = [*self.pending_ids, *input_ids]
        self.pending_ids = []
        return result

    def _save_pending(self, generated: list[int]) -> None:
        if not generated:
            raise RuntimeError("vLLM did not sample a token")
        last_token = generated[-1]
        self.pending_ids = [last_token]
        if last_token != self.eos_token_id:
            self.pending_ids.append(self.eos_token_id)

    def _decode_token_ids(self, token_ids: tuple[int, ...] | list[int]) -> str:
        if not token_ids:
            return ""
        return self.processor.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def _visible_result(self, step: _EngineStep) -> GenerationResult:
        visible_ids = tuple(
            token_id for token_id in step.token_ids if token_id != self.eos_token_id
        )
        finish_reason = (
            "eos"
            if step.token_ids and step.token_ids[-1] == self.eos_token_id
            else (step.finish_reason or "length")
        )
        prefill_ms = (
            (step.first_token_at - step.started_at) * 1000
            if step.first_token_at is not None
            else None
        )
        end_at = step.last_token_at or step.first_token_at
        inference_ms = (end_at - step.started_at) * 1000 if end_at is not None else None
        return GenerationResult(
            text=self._decode_token_ids(visible_ids),
            token_ids=visible_ids,
            finish_reason=finish_reason,
            prefill_ms=prefill_ms,
            inference_ms=inference_ms,
        )

    def _turn_ids(self) -> list[int]:
        return build_audio_turn_ids(
            self.processor,
            audio_token_count=self.audio_tokens_per_chunk,
            system_prompt=self.system_prompt,
            first_turn=self.first_turn,
        )

    def _chunk_embeddings(self) -> torch.Tensor:
        if self.buffered_tokens != self.audio_tokens_per_chunk:
            raise RuntimeError(
                "Incremental commit token mismatch: "
                f"got {self.buffered_tokens}, expected {self.audio_tokens_per_chunk}"
            )
        if len(self._audio_embeddings) != self.audio_tokens_per_chunk:
            raise RuntimeError(
                "Incremental audio embedding mismatch: "
                f"got {len(self._audio_embeddings)}, "
                f"expected {self.audio_tokens_per_chunk}"
            )
        return torch.cat(self._audio_embeddings, dim=0)

    async def add_audio_token(self, inputs: BatchFeature) -> None:
        """编码一个 audio token 并留下，凑满一个模型 chunk 再送进 vLLM。"""
        if self.buffered_tokens >= self.audio_tokens_per_chunk:
            raise RuntimeError("The current audio chunk is already full")
        embeddings = await self._encode_audio(inputs)
        if embeddings.shape[0] != 1:
            raise ValueError(
                "Incremental audio prefill requires one audio token, got "
                f"{embeddings.shape[0]}"
            )
        self._audio_embeddings.append(embeddings)
        self.buffered_tokens += 1

    async def commit(self) -> GenerationResult:
        """提交攒好的一个模型 chunk，采样本轮文本。"""
        embeddings = self._chunk_embeddings()
        step = _EngineStep(
            prompt_token_ids=self._prepend_pending(self._turn_ids()),
            audio_embeddings=embeddings,
            sampling_params=self._sampling_params(max_tokens=self.max_new_tokens),
        )
        await self._submit(step)
        self._save_pending(step.token_ids)
        self._audio_embeddings.clear()
        self.buffered_tokens = 0
        self.first_turn = False
        return self._visible_result(step)

    async def close(self) -> None:
        """停掉这条 vLLM 请求，丢掉音频 cache。"""
        self.audio_state = StreamVADAudioState()
        self.pending_ids = []
        self._audio_embeddings.clear()
        self.buffered_tokens = 0
        task = self._engine_task
        self._engine_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task


def create_async_llm(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    gpu_memory_utilization: float = 0.75,
    async_scheduling: bool = False,
) -> AsyncLLM:
    """所有连接共享的 Qwen 引擎。

    StreamingInput 的逻辑 step 必须和 vLLM 输出严格一一对应。异步调度可能
    在 stop 之后还留下 in-flight 尾帧，那些 token 对不上当前 step，会串到
    下一个音频 chunk。所以这里默认关掉 async_scheduling。
    """
    engine_kwargs: dict[str, Any] = {
        "model": model_path,
        "tokenizer": model_path,
        "dtype": dtype,
        "trust_remote_code": True,
        "enable_mm_embeds": True,
        "limit_mm_per_prompt": {"audio": 0},
        "mm_processor_cache_gb": 0,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": True,
        "async_scheduling": async_scheduling,
    }
    return AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_kwargs))


class VLLMRuntime:
    """进程里共享的引擎和音频编码器。每个 WebSocket 再开自己的 session。"""

    def __init__(
        self,
        *,
        model_path: Path,
        config: StreamVADMistralQwen35Config,
        processor: StreamVADMistralQwen35Processor,
        audio_frontend: StreamVADAudioFrontend,
        engine: AsyncLLM,
        audio_tokens_per_chunk: int,
        audio_chunk_samples: int,
    ) -> None:
        self.model_path = model_path
        self.config = config
        self.processor = processor
        self.audio_frontend = audio_frontend
        self.engine = engine
        self.audio_tokens_per_chunk = audio_tokens_per_chunk
        self.audio_chunk_samples = audio_chunk_samples
        self.audio_chunk_seconds = audio_chunk_samples / int(
            processor.feature_extractor.sampling_rate
        )
        self.audio_lock = asyncio.Lock()

    @classmethod
    def load(
        cls,
        model_path: Path,
        *,
        device: str,
        dtype: str,
        gpu_memory_utilization: float,
    ) -> VLLMRuntime:
        config = StreamVADMistralQwen35Config.from_pretrained(
            model_path,
            local_files_only=True,
        )
        processor = StreamVADMistralQwen35Processor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        if config.audio_tokens_per_chunk != processor.audio_tokens_per_chunk:
            raise RuntimeError(
                "实时检查点的音频chunk配置不一致："
                f"config.json audio_tokens_per_chunk={config.audio_tokens_per_chunk!r}，"
                "processor_config.json audio_tokens_per_chunk="
                f"{processor.audio_tokens_per_chunk!r}"
            )
        samples = audio_chunk_num_samples(processor, config)
        frontend = StreamVADAudioFrontend.from_pretrained(
            model_path,
            device=device,
            dtype=getattr(torch, dtype),
        )
        engine = create_async_llm(
            str(model_path),
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            async_scheduling=False,
        )
        return cls(
            model_path=model_path,
            config=config,
            processor=processor,
            audio_frontend=frontend,
            engine=engine,
            audio_tokens_per_chunk=int(config.audio_tokens_per_chunk),
            audio_chunk_samples=samples,
        )

    def open_session(
        self,
        *,
        instructions: str,
        max_new_tokens: int,
    ) -> tuple[StreamVADMistralQwen35Processor, VLLMStreamSession]:
        """每个连接一份波形状态；tokenizer 和特征提取器继续共享。"""
        processor = type(self.processor)(
            feature_extractor=self.processor.feature_extractor,
            tokenizer=self.processor.tokenizer,
            chat_template=getattr(self.processor, "chat_template", None),
            audio_token=self.processor.audio_token,
            audio_bos_token=self.processor.audio_bos_token,
            audio_eos_token=self.processor.audio_eos_token,
            audio_tokens_per_chunk=self.processor.audio_tokens_per_chunk,
        )
        # 每步吐一个 audio token。凑满一个模型 chunk 再由 commit 提交。
        processor.start_audio_stream(self.config, audio_tokens_per_step=1)
        session = VLLMStreamSession(
            engine=self.engine,
            audio_frontend=self.audio_frontend,
            processor=processor,
            audio_lock=self.audio_lock,
            system_prompt=instructions,
            max_new_tokens=max_new_tokens,
        )
        return processor, session

    def shutdown(self) -> None:
        self.engine.shutdown()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

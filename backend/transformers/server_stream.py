"""全双工 Transformers 服务：收 16 kHz PCM，按模型 chunk 吐文本。

8002 的交互服务连 ws://127.0.0.1:8001/v1/realtime。一条连接先按
llama.cpp 的字段发 session.update，再持续发 input_audio_buffer.append
里的 base64 PCM。特征凑满一个模型 chunk 就采样这一块的文本。

启动：python -m backend.transformers.server_stream <checkpoint> --port 8001
页面服务要用同一个端口：--backend-url ws://127.0.0.1:8001/v1/realtime
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, WebSocket
from transformers.feature_extraction_utils import BatchFeature

from ..base import BaseBackend, logger, mount_realtime, parse_serve_args, run_session
from .configuration_stream_vad_mistral import StreamVADMistralQwen35Config
from .modeling_stream_vad_mistral import StreamVADMistralQwen35ForConditionalGeneration
from .processing_stream_vad_mistral import StreamVADMistralQwen35Processor

NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"
THINK_TOKENS = ("<think>", "</think>")


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str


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
) -> torch.Tensor:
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
    ).input_ids


def audio_chunk_num_samples(
    processor: StreamVADMistralQwen35Processor,
    config: StreamVADMistralQwen35Config,
) -> int:
    audio_tokens_per_chunk = getattr(config, "audio_tokens_per_chunk", None)
    if (
        isinstance(audio_tokens_per_chunk, bool)
        or not isinstance(audio_tokens_per_chunk, int)
        or audio_tokens_per_chunk <= 0
    ):
        raise RuntimeError(
            "实时推理要求config.audio_tokens_per_chunk为正整数，"
            f"实际为{audio_tokens_per_chunk!r}"
        )
    return (
        int(audio_tokens_per_chunk)
        * int(processor.audio_feature_downsample_factor)
        * int(processor.feature_extractor.hop_length)
    )


def think_token_ids(tokenizer) -> list[int]:
    token_ids = []
    for token in THINK_TOKENS:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1:
            raise RuntimeError(f"{token}必须编码成一个token")
        token_ids.append(encoded[0])
    return list(dict.fromkeys(token_ids))


class TransformersStreamSession:
    """一条连接自己的音频 cache 和文本 cache。模型权重在 runtime 里共享。"""

    def __init__(
        self,
        *,
        model: StreamVADMistralQwen35ForConditionalGeneration,
        processor: StreamVADMistralQwen35Processor,
        device: torch.device,
        gpu_lock: asyncio.Lock,
        system_prompt: str | None,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.gpu_lock = gpu_lock
        self.system_prompt = system_prompt or None
        self.max_new_tokens = max_new_tokens
        self.temperature = float(temperature)
        self.audio_tokens_per_chunk = int(processor.audio_tokens_per_chunk)
        self.think_token_ids = think_token_ids(processor.tokenizer)
        self.eos_token_id = int(processor.tokenizer.eos_token_id)
        self.pad_token_id = int(processor.tokenizer.pad_token_id)
        self.audio_cache = None
        self.padding_cache = None
        self.text_cache = None
        self.pending_ids: torch.Tensor | None = None
        self.buffered_tokens = 0
        self._audio_embeddings: list[torch.Tensor] = []
        self.first_turn = True

    def _encode_sync(self, inputs: BatchFeature) -> torch.Tensor:
        with torch.inference_mode():
            audio = self.model.get_streaming_audio_features(
                inputs.input_features.to(device=self.device, dtype=self.model.dtype),
                past_key_values=self.audio_cache,
                padding_cache=self.padding_cache,
            )
        self.audio_cache = audio.past_key_values
        self.padding_cache = audio.padding_cache
        features = audio.last_hidden_state
        if features.ndim == 3:
            if features.shape[0] != 1:
                raise ValueError(f"实时音频编码的批大小必须为1，实际为{features.shape[0]}")
            features = features.squeeze(0)
        if features.ndim != 2:
            raise ValueError(f"音频特征必须是[tokens, hidden]，实际为{tuple(features.shape)}")
        return features

    async def add_audio_token(self, inputs: BatchFeature) -> None:
        """编码一个 audio token 并留下，凑满一个模型 chunk 再采样。"""
        if self.buffered_tokens >= self.audio_tokens_per_chunk:
            raise RuntimeError("当前音频chunk已经满了")
        async with self.gpu_lock:
            features = await asyncio.to_thread(self._encode_sync, inputs)
        feature_length = inputs.feature_attention_mask.sum(dim=1)
        expected = int(self.processor.get_audio_token_lengths(feature_length).item())
        if features.shape[0] != expected:
            raise RuntimeError(f"音频token数量不一致：features={features.shape[0]}，expected={expected}")
        if features.shape[0] != 1:
            raise ValueError(f"增量音频编码要求1个audio token，实际为{features.shape[0]}")
        self._audio_embeddings.append(features)
        self.buffered_tokens += 1

    def _chunk_embeddings(self) -> torch.Tensor:
        if self.buffered_tokens != self.audio_tokens_per_chunk:
            raise RuntimeError(
                f"提交的audio token数量是{self.buffered_tokens}，期望{self.audio_tokens_per_chunk}"
            )
        if len(self._audio_embeddings) != self.audio_tokens_per_chunk:
            raise RuntimeError(
                f"音频特征数量是{len(self._audio_embeddings)}，期望{self.audio_tokens_per_chunk}"
            )
        return torch.cat(self._audio_embeddings, dim=0)

    def _cache_length(self) -> int:
        return 0 if self.text_cache is None else self.text_cache.get_seq_length()

    def _prepare_generation_input(
        self,
        input_ids: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """把上一轮最后一个 token 接到这次 prompt 前面，并推进循环 cache。"""
        input_ids = input_ids.to(self.device)
        if self.pending_ids is not None:
            input_ids = torch.cat((self.pending_ids.to(self.device), input_ids), dim=1)
            self.pending_ids = None
        if self.text_cache is None:
            return input_ids, audio_features

        audio_token_id = int(self.model.config.audio_token_id)
        actual_audio_tokens = int((input_ids[0] == audio_token_id).count_nonzero().item())
        if actual_audio_tokens != int(audio_features.shape[0]):
            raise ValueError(
                f"实时提示与音频特征数量不匹配：tokens={actual_audio_tokens}，features={audio_features.shape[0]}"
            )
        prefill_ids = input_ids[:, :-1]
        last_token = input_ids[:, -1:]
        prefill_audio_tokens = int((prefill_ids[0] == audio_token_id).count_nonzero().item())
        if prefill_ids.shape[1]:
            past_length = self._cache_length()
            kwargs = {
                "input_ids": prefill_ids,
                "attention_mask": torch.ones(
                    (1, past_length + prefill_ids.shape[1]),
                    dtype=torch.long,
                    device=self.device,
                ),
                "past_key_values": self.text_cache,
                "cache_position": torch.arange(
                    past_length,
                    past_length + prefill_ids.shape[1],
                    device=self.device,
                ),
                "use_cache": True,
                "logits_to_keep": 1,
            }
            if prefill_audio_tokens:
                kwargs["audio_features"] = audio_features[:prefill_audio_tokens]
            output = self.model(**kwargs)
            self.text_cache = output.past_key_values
        last_feature = None
        if int(last_token.item()) == audio_token_id:
            last_feature = audio_features[prefill_audio_tokens : prefill_audio_tokens + 1]
        return last_token, last_feature

    def _commit_sync(self) -> GenerationResult:
        with torch.inference_mode():
            audio_features = self._chunk_embeddings()
            turn_ids = build_audio_turn_ids(
                self.processor,
                audio_token_count=self.audio_tokens_per_chunk,
                system_prompt=self.system_prompt,
                first_turn=self.first_turn,
            )
            input_ids, generate_features = self._prepare_generation_input(turn_ids, audio_features)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            started_at = time.perf_counter()
            past_length = self._cache_length()
            # Do not pass cache_position into generate(): transformers 5.22 does not
            # refresh a user-supplied cache_position across decode steps, which
            # both misaligned RoPE and broke the audio_features drop guard.
            generation_kwargs = {
                "input_ids": input_ids,
                "attention_mask": torch.ones(
                    (1, past_length + input_ids.shape[1]),
                    dtype=torch.long,
                    device=self.device,
                ),
                "past_key_values": self.text_cache,
                "do_sample": self.temperature > 0,
                "max_new_tokens": self.max_new_tokens,
                "suppress_tokens": self.think_token_ids,
                "eos_token_id": self.eos_token_id,
                "pad_token_id": self.pad_token_id,
                "use_cache": True,
                "return_dict_in_generate": True,
            }
            if self.temperature > 0:
                generation_kwargs["temperature"] = self.temperature
            if generate_features is not None:
                generation_kwargs["audio_features"] = generate_features
            generated = self.model.generate(**generation_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.text_cache = generated.past_key_values
            new_tokens = generated.sequences[:, input_ids.shape[1] :]
            if new_tokens.shape[1] == 0:
                raise RuntimeError("实时推理未返回token")
            generated_token_ids = [int(item) for item in new_tokens[0].tolist()]
            visible_ids = tuple(
                token_id for token_id in generated_token_ids if token_id != self.eos_token_id
            )
            text = ""
            if visible_ids:
                text = self.processor.tokenizer.decode(
                    list(visible_ids),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            self.pending_ids = new_tokens[:, -1:]
            if int(self.pending_ids.item()) != self.eos_token_id:
                self.pending_ids = torch.cat(
                    (self.pending_ids, torch.tensor([[self.eos_token_id]], device=self.device)),
                    dim=1,
                )
            self._audio_embeddings.clear()
            self.buffered_tokens = 0
            self.first_turn = False
            finish_reason = "eos" if generated_token_ids[-1] == self.eos_token_id else "max_tokens"
            logger.info(
                "chunk generate %.1f ms tokens=%s text=%r",
                (time.perf_counter() - started_at) * 1000,
                len(visible_ids),
                text,
            )
            return GenerationResult(text=text, token_ids=visible_ids, finish_reason=finish_reason)

    async def commit(self) -> GenerationResult:
        async with self.gpu_lock:
            return await asyncio.to_thread(self._commit_sync)

    async def close(self) -> None:
        self.audio_cache = None
        self.padding_cache = None
        self.text_cache = None
        self.pending_ids = None
        self._audio_embeddings.clear()
        self.buffered_tokens = 0


def _clone_processor(
    processor: StreamVADMistralQwen35Processor,
) -> StreamVADMistralQwen35Processor:
    return type(processor)(
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        chat_template=getattr(processor, "chat_template", None),
        audio_token=processor.audio_token,
        audio_bos_token=processor.audio_bos_token,
        audio_eos_token=processor.audio_eos_token,
        audio_tokens_per_chunk=processor.audio_tokens_per_chunk,
    )


class TransformersRuntime:
    """进程里共享的模型和处理器。每个 WebSocket 再开自己的 session。"""

    def __init__(
        self,
        *,
        model_path: Path,
        model: StreamVADMistralQwen35ForConditionalGeneration,
        config: StreamVADMistralQwen35Config,
        processor: StreamVADMistralQwen35Processor,
        audio_tokens_per_chunk: int,
        audio_chunk_samples: int,
    ) -> None:
        self.model_path = model_path
        self.model = model
        self.config = config
        self.processor = processor
        self.device = torch.device(model.device)
        self.audio_tokens_per_chunk = audio_tokens_per_chunk
        self.audio_chunk_samples = audio_chunk_samples
        self.audio_chunk_seconds = audio_chunk_samples / int(
            processor.feature_extractor.sampling_rate
        )
        self.gpu_lock = asyncio.Lock()

    @classmethod
    def load(cls, model_path: Path, *, device: str, dtype: str) -> TransformersRuntime:
        torch_device = torch.device(device)
        if torch_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"{torch_device}不可用")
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
        model = StreamVADMistralQwen35ForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            dtype=getattr(torch, dtype),
            device_map=str(torch_device),
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).eval()
        samples = audio_chunk_num_samples(processor, config)
        return cls(
            model_path=model_path,
            model=model,
            config=config,
            processor=processor,
            audio_tokens_per_chunk=int(config.audio_tokens_per_chunk),
            audio_chunk_samples=samples,
        )

    def open_session(
        self,
        *,
        instructions: str,
        max_new_tokens: int,
        temperature: float,
    ) -> tuple[StreamVADMistralQwen35Processor, TransformersStreamSession]:
        processor = _clone_processor(self.processor)
        processor.start_audio_stream(self.config, audio_tokens_per_step=1)
        session = TransformersStreamSession(
            model=self.model,
            processor=processor,
            device=self.device,
            gpu_lock=self.gpu_lock,
            system_prompt=instructions,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return processor, session

    async def _features_for_one_chunk(
        self,
        processor: StreamVADMistralQwen35Processor,
    ) -> list[BatchFeature]:
        """静音补到能切出一个模型 chunk。首窗还要 STFT 的右侧重叠。"""
        extra = int(processor.feature_extractor.win_length)
        waveform = np.zeros(self.audio_chunk_samples + extra, dtype=np.float32)
        features: list[BatchFeature] = []
        output = await asyncio.to_thread(
            processor.process_audio_chunk, waveform, is_final=False,
        )
        while output is not None and len(features) < self.audio_tokens_per_chunk:
            features.append(output)
            output = await asyncio.to_thread(
                processor.process_audio_chunk, None, is_final=False,
            )
        if len(features) < self.audio_tokens_per_chunk:
            raise RuntimeError(
                f"预热只得到{len(features)}个audio token，期望{self.audio_tokens_per_chunk}个"
            )
        return features

    async def warmup(self) -> None:
        """启动时跑通首轮和续写两条 generate，避免第一段音频卡在 CUDA 编译上。"""
        logger.info("Transformers CUDA warmup started.")
        started_at = time.perf_counter()
        processor, session = self.open_session(
            instructions="",
            max_new_tokens=1,
            temperature=0.0,
        )
        try:
            # 同一条会话跑两段：第一段编译首轮模板，第二段编译续写模板。
            for _ in range(2):
                for feature in await self._features_for_one_chunk(processor):
                    await session.add_audio_token(feature)
                await session.commit()
        finally:
            await session.close()
            processor.reset_audio_stream()
        logger.info(
            "Transformers CUDA warmup finished in %.2f seconds.",
            time.perf_counter() - started_at,
        )

    def shutdown(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


DEVICE = "cuda:0"
DTYPE = "bfloat16"


class TransformersBackend(BaseBackend):
    """编码器按 audio token 推进，凑满一个模型 chunk 再采样文本。"""

    def __init__(self, websocket: WebSocket, runtime: TransformersRuntime) -> None:
        super().__init__(websocket, runtime)
        self.runtime: TransformersRuntime = runtime
        self.processor = None
        self.model: TransformersStreamSession | None = None
        # 网络包边界不是模型 chunk 边界。一个包可能吐出多个 audio token，
        # 跨过当前 chunk 的部分留给下一次采样。
        self.pending_audio_inputs: deque[BatchFeature] = deque()

    async def open_model(self) -> None:
        self.processor, self.model = self.runtime.open_session(
            instructions=self.settings.instructions,
            max_new_tokens=self.settings.max_new_tokens_per_chunk,
            temperature=self.settings.temperature,
        )

    async def close_model(self) -> None:
        if self.model is not None:
            await self.model.close()
        if self.processor is not None:
            self.processor.reset_audio_stream()

    def session_details(self) -> dict:
        return {
            "audio_tokens_per_chunk": self.runtime.audio_tokens_per_chunk,
            "input_audio_chunk_seconds": self.runtime.audio_chunk_seconds,
        }

    def _process_audio_chunk(self, samples: np.ndarray) -> list[BatchFeature]:
        """把一段波形切成一个个 audio token 的特征。"""
        outputs = []
        output = self.processor.process_audio_chunk(samples, is_final=False)
        while output is not None:
            outputs.append(output)
            output = self.processor.process_audio_chunk(None, is_final=False)
        return outputs

    async def consume_pcm(self, samples: np.ndarray) -> None:
        outputs = await asyncio.to_thread(self._process_audio_chunk, samples)
        self.pending_audio_inputs.extend(outputs)
        await self._drain_ready_chunks()

    async def _drain_ready_chunks(self) -> None:
        """有 token 就编码；凑满一个模型 chunk 就生成文本。"""
        model = self.model
        if model is None:
            raise RuntimeError("会话尚未初始化")
        total_audio_tokens = model.audio_tokens_per_chunk
        while True:
            while self.pending_audio_inputs and model.buffered_tokens < total_audio_tokens:
                inputs = self.pending_audio_inputs.popleft()
                await model.add_audio_token(inputs)
            if model.buffered_tokens != total_audio_tokens:
                return
            await self._finish_audio_chunk()

    async def _finish_audio_chunk(self) -> None:
        model = self.model
        if model is None:
            raise RuntimeError("会话尚未初始化")
        await self.emit_generation(await model.commit())


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    if BaseBackend.model_path is None:
        raise RuntimeError("未提供模型路径，请用参数启动服务")
    app.state.runtime = TransformersRuntime.load(
        BaseBackend.model_path,
        device=DEVICE,
        dtype=DTYPE,
    )
    logger.info(
        "Transformers realtime runtime ready: audio_tokens_per_chunk=%r",
        app.state.runtime.audio_tokens_per_chunk,
    )
    await app.state.runtime.warmup()
    try:
        yield
    finally:
        app.state.runtime.shutdown()
        del app.state.runtime


async def _realtime_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    await run_session(
        websocket,
        TransformersBackend(websocket, websocket.app.state.runtime),
    )


app = FastAPI(
    title="StreamVADMistralQwen35 Realtime Server",
    lifespan=_lifespan,
)
mount_realtime(app, _realtime_endpoint)


def main() -> None:
    args = parse_serve_args("Start the StreamVADMistralQwen35 realtime server.")
    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

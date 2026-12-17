# coding:utf-8
"""vLLM realtime 服务"""

from __future__ import annotations

import asyncio
import os
import sys
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_runtime_env() -> None:
    """EngineCore/spawn 需要 conda 的 libstdc++（含 GLIBCXX_3.4.32）。

    FlashInfer JIT 的 sampling.so 会链到该符号；系统 libstdc++ 只有到 3.4.30。
    只改 LD_LIBRARY_PATH，不关 FlashInfer sampler。
    """
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_lib = str(Path(conda_prefix) / "lib")
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [p for p in ld.split(os.pathsep) if p]
        if conda_lib not in parts:
            os.environ["LD_LIBRARY_PATH"] = (
                conda_lib if not parts else conda_lib + os.pathsep + ld
            )


_ensure_runtime_env()

import numpy as np
from fastapi import FastAPI, WebSocket
from transformers.feature_extraction_utils import BatchFeature

from backend.base import BaseBackend, logger, mount_realtime, parse_serve_args, run_session
from backend.vllm_server.vllm_session import VLLMRuntime, VLLMStreamSession

DEVICE = "cuda:0"
DTYPE = "bfloat16"
GPU_MEMORY_UTILIZATION_ENV = (
    "STREAM_VAD_MISTRAL_125HZ_QWEN35_VLLM_GPU_MEMORY_UTILIZATION"
)
GPU_MEMORY_UTILIZATION = float(os.environ.get(GPU_MEMORY_UTILIZATION_ENV, "0.75"))


class VLLMBackend(BaseBackend):
    """编码器按 audio token 推进，凑满一个模型 chunk 再交给 vLLM 采样。"""

    def __init__(self, websocket: WebSocket, runtime: VLLMRuntime) -> None:
        super().__init__(websocket, runtime)
        self.runtime: VLLMRuntime = runtime
        self.processor = None
        self.vllm: VLLMStreamSession | None = None
        # 网络包边界不是模型 chunk 边界。一个包可能吐出多个 audio token，
        # 跨过当前 chunk 的部分留给下一次采样。
        self.pending_audio_inputs: deque[BatchFeature] = deque()

    async def open_model(self) -> None:
        self.processor, self.vllm = self.runtime.open_session(
            instructions=self.settings.instructions,
            max_new_tokens=self.settings.max_new_tokens_per_chunk,
            temperature=self.settings.temperature,
        )

    async def close_model(self) -> None:
        if self.vllm is not None:
            await self.vllm.close()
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
        model = self.vllm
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
        model = self.vllm
        if model is None:
            raise RuntimeError("会话尚未初始化")
        await self.emit_generation(await model.commit())


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    if BaseBackend.model_path is None:
        raise RuntimeError("未提供模型路径，请用参数启动服务")
    app.state.runtime = VLLMRuntime.load(
        BaseBackend.model_path,
        device=DEVICE,
        dtype=DTYPE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    )
    logger.info(
        "vLLM realtime runtime ready: audio_tokens_per_chunk=%r",
        app.state.runtime.audio_tokens_per_chunk,
    )
    try:
        yield
    finally:
        app.state.runtime.shutdown()
        del app.state.runtime


async def _realtime_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    await run_session(
        websocket,
        VLLMBackend(websocket, websocket.app.state.runtime),
    )


app = FastAPI(
    title="StreamVADMistralQwen35 Realtime Server",
    lifespan=_lifespan,
)
mount_realtime(app, _realtime_endpoint)


def main() -> None:
    args = parse_serve_args("Start the StreamVADMistralQwen35 vLLM realtime server.")
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = (
        str(_REPO_ROOT)
        if not existing
        else str(_REPO_ROOT) + os.pathsep + existing
    )
    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

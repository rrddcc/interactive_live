# coding:utf-8
# 
from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import json
import logging
import os
import sys
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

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
            os.environ["LD_LIBRARY_PATH"] = (conda_lib if not parts else conda_lib + os.pathsep + ld)


_ensure_runtime_env()

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers.feature_extraction_utils import BatchFeature

from backend.vllm_server.vllm_session import VLLMRuntime, VLLMStreamSession

HOST = "0.0.0.0"
PORT = 8001
WORKERS = 1
APP_IMPORT_PATH = "backend.vllm_server.server_stream_vllm:app"
MODEL_PATH_ENV = "STREAM_VAD_MISTRAL_125HZ_QWEN35_REALTIME_MODEL_PATH"
IDLE_TIMEOUT_ENV = "STREAM_VAD_MISTRAL_125HZ_QWEN35_IDLE_TIMEOUT_SECONDS"
GPU_MEMORY_UTILIZATION_ENV = (
    "STREAM_VAD_MISTRAL_125HZ_QWEN35_VLLM_GPU_MEMORY_UTILIZATION"
)
DEFAULT_MAX_TOKENS_ENV = (
    "STREAM_VAD_MISTRAL_125HZ_QWEN35_DEFAULT_MAX_NEW_TOKENS_PER_CHUNK"
)

_model_path_from_env = os.environ.get(MODEL_PATH_ENV)
MODEL_PATH = (
    Path(_model_path_from_env).expanduser().resolve()
    if _model_path_from_env
    else None
)
DEVICE = "cuda:0"
DTYPE = "bfloat16"
DEFAULT_MAX_NEW_TOKENS_PER_CHUNK = int(os.environ.get(DEFAULT_MAX_TOKENS_ENV, "10"))
IDLE_TIMEOUT_SECONDS = float(os.environ.get(IDLE_TIMEOUT_ENV, "10"))
GPU_MEMORY_UTILIZATION = float(os.environ.get(GPU_MEMORY_UTILIZATION_ENV, "0.75"))
MAX_BUFFERED_AUDIO_SECONDS = 10
MAX_PENDING_INPUT_ITEMS = 4096
MAX_OUTBOUND_EVENTS = 4096
OUTBOUND_EVENT_TIMEOUT_SECONDS = 5.0
WATCHDOG_INTERVAL_SECONDS = 0.25

logger = logging.getLogger("uvicorn.error")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def format_validation_error(error: ValidationError) -> str:
    static = {
        "missing": "缺少字段",
        "extra_forbidden": "不允许额外字段",
        "string_type": "必须是字符串",
        "int_type": "必须是整数",
        "list_type": "必须是列表",
    }
    messages: list[str] = []
    for detail in error.errors(include_url=False):
        location = ".".join(str(item) for item in detail.get("loc", ()))
        error_type = detail.get("type")
        context = detail.get("ctx") or {}
        if error_type == "literal_error":
            message = f"必须为{context.get('expected')}"
        elif error_type == "greater_than":
            message = f"必须大于{context.get('gt')}"
        elif error_type == "string_too_short":
            message = f"长度不能小于{context.get('min_length')}"
        else:
            message = static.get(error_type, "值无效")
        messages.append(f"{location}：{message}" if location else message)
    return "参数校验失败：" + "；".join(messages)


def get_time_str() -> str:
    """返回精确到毫秒的当前北京时间，如：2026:08:31:12:01:12:123"""
    beijing_timezone = timezone(timedelta(hours=8))
    return datetime.now(beijing_timezone).strftime("%Y:%m:%d:%H:%M:%S:%f")[:-3]


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_type: Literal["pcm"] = "pcm"
    input_audio_format: Literal["pcm_s16le"] = "pcm_s16le"
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    max_new_tokens_per_chunk: int = Field(
        default=DEFAULT_MAX_NEW_TOKENS_PER_CHUNK,
        gt=0,
        strict=True,
    )
    instructions: str = ""
    # 与 backend/base.py / server_realtime_interaction 的 llama.cpp 形 session 对齐。
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # 按 token 编码，凑满一个模型 chunk 再采样。
    incremental_audio_prefill: Literal[True] = True


def adapt_llama_session(session: dict[str, Any]) -> dict[str, Any]:
    """把 llama.cpp 的 session 字段收成上面的设置。"""
    adapted = dict(session)
    session_type = adapted.pop("type", "realtime")
    if session_type != "realtime":
        raise ValueError("session.type必须为realtime")
    modalities = adapted.pop("output_modalities", ["text"])
    if modalities != ["text"]:
        raise ValueError("output_modalities必须为['text']")
    if "max_new_tokens_per_chunk" not in adapted and "max_output_tokens" in adapted:
        adapted["max_new_tokens_per_chunk"] = adapted.pop("max_output_tokens")
    else:
        adapted.pop("max_output_tokens", None)
    audio = adapted.pop("audio", None)
    if audio is not None:
        if not isinstance(audio, dict):
            raise ValueError("session.audio必须是对象")
        audio_input = audio.get("input") or {}
        if not isinstance(audio_input, dict):
            raise ValueError("session.audio.input必须是对象")
        audio_format = audio_input.get("format") or {}
        if not isinstance(audio_format, dict):
            raise ValueError("session.audio.input.format必须是对象")
        if audio_format.get("type", "audio/pcm") != "audio/pcm":
            raise ValueError("session.audio.input.format.type必须为audio/pcm")
        if "rate" in audio_format:
            adapted["sample_rate"] = audio_format["rate"]
    return adapted


class SessionUpdateEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["session.update"]
    event_id: str | None = None
    session: SessionSettings

    @model_validator(mode="before")
    @classmethod
    def accept_llama_session(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("session"), dict):
            value = dict(value)
            value["session"] = adapt_llama_session(value["session"])
        return value


class AudioAppendEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["input_audio_buffer.append"]
    event_id: str | None = None
    audio: str = Field(min_length=1)


class InputBackpressureError(ValueError):
    """入口队列满了，不能再收。"""


class RealtimeSession:
    _STOP = object()

    @staticmethod
    def decode_pcm16(payload: bytes) -> np.ndarray:
        """pcm_s16le 转成 [-1, 1] 的 float32。"""
        if not payload:
            raise ValueError("音频不能为空")
        if len(payload) % 2:
            raise ValueError("pcm_s16le音频的字节数必须为偶数")
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
        return np.ascontiguousarray(samples / 32768.0)

    @classmethod
    def decode_base64_pcm16(cls, payload: str) -> np.ndarray:
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("音频不是有效的Base64") from error
        return cls.decode_pcm16(raw)

    def __init__(self, websocket: WebSocket, runtime: VLLMRuntime) -> None:
        self.websocket = websocket
        self.runtime = runtime
        self.audio_chunk_samples = runtime.audio_chunk_samples
        self.id = _new_id("sess")
        self.settings = SessionSettings()
        self.updated = False
        self.processor = None
        self.vllm: VLLMStreamSession | None = None
        self.input_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_PENDING_INPUT_ITEMS)
        self.processing_input = False
        self.output_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_OUTBOUND_EVENTS)
        self.last_activity = asyncio.get_running_loop().time()
        self.event_sequence = 0
        # 已经进队列、但模型还没完成的采样数。取出网络包之后仍要计入，
        # 否则排队中的特征会绕过 10 秒上限。
        self.buffered_audio_samples = 0
        # 网络包边界不是模型 chunk 边界。一个包可能吐出多个 audio token，
        # 跨过当前 chunk 的部分留给下一次采样。
        self.pending_audio_inputs: deque[BatchFeature] = deque()
        self.close_reason = "client_disconnected"
        self.closed = False

    def touch(self) -> None:
        self.last_activity = asyncio.get_running_loop().time()

    async def emit(self, event_type: str, **payload: Any) -> None:
        if self.closed:
            return
        event = {
            "type": event_type,
            "event_id": _new_id("evt"),
            "sequence": self.event_sequence,
            **payload,
        }
        self.event_sequence += 1
        await self.output_queue.put(event)
        logger.info(f"{payload}, timestamp:{get_time_str()}")
        self.touch()

    async def initialize(self, event: SessionUpdateEvent) -> None:
        if self.updated:
            raise ValueError("session.update只能发送一次")
        self.settings = event.session
        self.processor, self.vllm = self.runtime.open_session(
            instructions=self.settings.instructions,
            max_new_tokens=self.settings.max_new_tokens_per_chunk,
            temperature=self.settings.temperature,
        )
        self.updated = True
        await self.emit("session.updated", session=self.public_session())

    def public_session(self) -> dict[str, Any]:
        session = {
            "id": self.id,
            "object": "realtime.session",
            "model": str(MODEL_PATH),
            "output_modalities": ["text"],
            "audio_type": self.settings.audio_type,
            "input_audio_format": self.settings.input_audio_format,
            "sample_rate": self.settings.sample_rate,
            "channels": self.settings.channels,
            "max_new_tokens_per_chunk": self.settings.max_new_tokens_per_chunk,
            "idle_timeout": IDLE_TIMEOUT_SECONDS,
        }
        if self.updated:
            session["audio_tokens_per_chunk"] = self.runtime.audio_tokens_per_chunk
            session["input_audio_chunk_seconds"] = self.runtime.audio_chunk_seconds
        return session

    async def handle_client_event(self, payload: dict[str, Any]) -> None:
        event_type = payload.get("type")
        if event_type == "session.update":
            await self.initialize(SessionUpdateEvent.model_validate(payload))
            return
        if event_type == "input_audio_buffer.append":
            event = AudioAppendEvent.model_validate(payload)
            await self.enqueue_audio(self.decode_base64_pcm16(event.audio))
            return
        raise ValueError(f"不支持的实时事件类型：{event_type!r}")

    async def enqueue_audio(self, samples: np.ndarray) -> None:
        self._require_updated()
        sample_count = int(samples.size)
        limit = self.settings.sample_rate * MAX_BUFFERED_AUDIO_SECONDS
        if self.buffered_audio_samples + sample_count > limit:
            raise ValueError(f"缓存的实时音频超过{MAX_BUFFERED_AUDIO_SECONDS}秒")
        self.buffered_audio_samples += sample_count
        try:
            self.input_queue.put_nowait(samples)
        except asyncio.QueueFull as error:
            self.buffered_audio_samples -= sample_count
            raise InputBackpressureError(
                "待处理输入队列已满（"
                f"{MAX_PENDING_INPUT_ITEMS}项），请降低音频发送速率"
            ) from error
        except BaseException:
            self.buffered_audio_samples -= sample_count
            raise

    def _require_updated(self) -> None:
        if not self.updated:
            raise ValueError("发送音频或对话前请先发送session.update")

    def _complete_audio_chunk(self, sample_count: int) -> None:
        if sample_count > self.buffered_audio_samples:
            raise RuntimeError(
                "完成的音频采样数超过尚未完成的输入："
                f"completed={sample_count}, buffered={self.buffered_audio_samples}"
            )
        self.buffered_audio_samples -= sample_count

    def _process_audio_chunk(self, samples: np.ndarray) -> list[BatchFeature]:
        """把一段波形切成一个个 audio token 的特征。"""
        outputs = []
        output = self.processor.process_audio_chunk(samples, is_final=False)
        while output is not None:
            outputs.append(output)
            output = self.processor.process_audio_chunk(None, is_final=False)
        return outputs

    async def run_input_actor(self) -> None:
        """从队列取 PCM，凑满一个模型 chunk 就交给 vLLM。"""
        while True:
            work = await self.input_queue.get()
            self.processing_input = True
            try:
                if work is self._STOP:
                    return
                outputs = await asyncio.to_thread(self._process_audio_chunk, work)
                self.pending_audio_inputs.extend(outputs)
                await self._drain_ready_chunks()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.exception(f"实时输入处理失败：session_id={self.id}")
                self.close_reason = "input_processing_error"
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        self.emit_error("input_processing_error", str(error)),
                        timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
                    )
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.output_queue.join(), timeout=1.0)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        self.websocket.close(code=1011, reason="input_processing_error"),
                        timeout=1.0,
                    )
                return
            finally:
                self.processing_input = False
                self.touch()
                self.input_queue.task_done()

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
        """采样当前模型 chunk。8002 只认 delta 正文和 done。"""
        model = self.vllm
        if model is None:
            raise RuntimeError("会话尚未初始化")
        result = await model.commit()
        response_id = _new_id("resp")
        if result.text or result.token_ids:
            timing: dict[str, float] = {}
            if result.inference_ms is not None:
                timing["inference_ms"] = result.inference_ms
            if result.prefill_ms is not None:
                timing["prefill_ms"] = result.prefill_ms
            await self.emit(
                "response.output_text.delta",
                response_id=response_id,
                token_id=result.token_ids[0] if len(result.token_ids) == 1 else None,
                delta=result.text,
                token_ids=list(result.token_ids),
                **timing,
            )
        await self.emit(
            "response.output_text.done",
            response_id=response_id,
            text=result.text,
            token_ids=list(result.token_ids),
            finish_reason=result.finish_reason,
        )
        self._complete_audio_chunk(self.audio_chunk_samples)

    async def run_writer(self) -> None:
        while True:
            event = await self.output_queue.get()
            try:
                if event is self._STOP:
                    return
                await asyncio.wait_for(
                    self.websocket.send_json(event),
                    timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
                )
                self.touch()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.close_reason = "output_write_error"
                logger.warning("实时输出失败：session_id=%s error=%s", self.id, error)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        self.websocket.close(code=1011, reason="output_write_error"),
                        timeout=1.0,
                    )
                return
            finally:
                self.output_queue.task_done()

    async def run_watchdog(self) -> None:
        while not self.closed:
            await asyncio.sleep(WATCHDOG_INTERVAL_SECONDS)
            if self.processing_input or not self.input_queue.empty():
                continue
            idle = asyncio.get_running_loop().time() - self.last_activity
            if idle < IDLE_TIMEOUT_SECONDS:
                continue
            self.close_reason = "idle_timeout"
            await self.emit(
                "session.timeout",
                session_id=self.id,
                reason="idle_timeout",
                idle_timeout=IDLE_TIMEOUT_SECONDS,
            )
            await self.output_queue.join()
            with suppress(RuntimeError):
                await self.websocket.close(code=1000, reason="idle_timeout")
            return

    async def emit_error(self, code: str, message: str) -> None:
        await self.emit(
            "error",
            error={
                "type": "invalid_request_error",
                "code": code,
                "message": message,
                "param": None,
            },
        )

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.vllm is not None:
            await self.vllm.close()
        if self.processor is not None:
            self.processor.reset_audio_stream()
        logger.info(
            f"Realtime session closed: session_id={self.id} reason={self.close_reason}"
        )


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    if MODEL_PATH is None:
        raise RuntimeError(f"未设置{MODEL_PATH_ENV}，请使用模型路径启动服务")
    app.state.runtime = VLLMRuntime.load(
        MODEL_PATH,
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


async def _health() -> dict[str, str]:
    return {"status": "ok"}


async def _run_reader(websocket: WebSocket, session: RealtimeSession) -> None:
    try:
        while True:
            message = await websocket.receive()
            session.touch()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("bytes") is not None:
                    session._require_updated()
                    await session.enqueue_audio(session.decode_pcm16(message["bytes"]))
                elif message.get("text") is not None:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("实时事件必须是JSON对象")
                    await session.handle_client_event(payload)
            except ValidationError as error:
                await session.emit_error("invalid_event", format_validation_error(error))
            except InputBackpressureError as error:
                # 不能在收包循环里等队列。Uvicorn 把消息交给应用后会暂停传输，
                # 在这里等待的话 pong 也到不了 keepalive。直接拒绝并关掉。
                session.close_reason = "input_backpressure"
                logger.warning("实时输入队列已满：session_id=%s error=%s", session.id, error)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        session.emit_error("input_backpressure", str(error)),
                        timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
                    )
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(session.output_queue.join(), timeout=1.0)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        websocket.close(code=1013, reason="input_backpressure"),
                        timeout=1.0,
                    )
                return
            except (ValueError, TypeError) as error:
                await session.emit_error("invalid_event", str(error))
            # receive() 在 Uvicorn 已经有帧时会立刻返回。让一下，writer、
            # watchdog 和 WebSocket keepalive 才有机会跑。
            await asyncio.sleep(0)
    except WebSocketDisconnect:
        return


async def _realtime_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    session = RealtimeSession(websocket, websocket.app.state.runtime)
    reader = asyncio.create_task(_run_reader(websocket, session))
    writer = asyncio.create_task(session.run_writer())
    actor = asyncio.create_task(session.run_input_actor())
    watchdog = asyncio.create_task(session.run_watchdog())
    tasks = (reader, writer, actor, watchdog)
    try:
        await session.emit("session.created", session=session.public_session())
        completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in completed:
            task.result()
    except Exception:
        logger.exception(f"实时会话失败：session_id={session.id}")
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                session.emit_error("internal_error", "实时会话失败"),
                timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
            )
    finally:
        await session.close()
        for queue in (session.input_queue, session.output_queue):
            with suppress(asyncio.QueueFull):
                queue.put_nowait(session._STOP)
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the StreamVADMistralQwen35 realtime server."
    )
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--idle_timeout", type=float, default=10)
    parser.add_argument("--max_tokens", type=int, default=10)
    args = parser.parse_args()
    args.model_path = args.model_path.expanduser().resolve()
    return args


app = FastAPI(
    title="StreamVADMistralQwen35 Realtime Server",
    lifespan=_lifespan,
)
app.add_api_route("/health", _health, methods=["GET"])
app.add_api_websocket_route("/v1/realtime", _realtime_endpoint)


if __name__ == "__main__":
    args = parse_args()
    _ensure_runtime_env()
    os.environ[MODEL_PATH_ENV] = str(args.model_path)
    os.environ[IDLE_TIMEOUT_ENV] = str(args.idle_timeout)
    os.environ[DEFAULT_MAX_TOKENS_ENV] = str(args.max_tokens)
    # Keep repo root importable after exec → uvicorn re-imports the ASGI module.
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = (
        str(_REPO_ROOT)
        if not existing
        else str(_REPO_ROOT) + os.pathsep + existing
    )
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            APP_IMPORT_PATH,
            "--host",
            HOST,
            "--port",
            str(args.port),
            "--workers",
            str(WORKERS),
        ],
    )

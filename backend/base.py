"""三种推理后端共用的 /v1/realtime 传输。

页面服务发来的 session.update 和 PCM 在这里收口。子类只实现模型会话的
打开、关闭，以及把一段波形变成文本。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import json
import logging
import uuid
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

logger = logging.getLogger("uvicorn.error")

MAX_BUFFERED_AUDIO_SECONDS = 10
MAX_PENDING_INPUT_ITEMS = 4096
MAX_OUTBOUND_EVENTS = 4096
OUTBOUND_EVENT_TIMEOUT_SECONDS = 5.0
WATCHDOG_INTERVAL_SECONDS = 0.25


def new_id(prefix: str) -> str:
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


class BaseBackend:
    """一条 WebSocket 上的传输。vLLM 和 llama.cpp 覆盖模型相关的三个方法。"""

    max_new_tokens = 10
    idle_timeout_seconds = 10.0
    model_path: Path | None = None
    _STOP = object()

    def __init__(self, websocket: WebSocket, runtime: Any) -> None:
        self.websocket = websocket
        self.runtime = runtime
        self.audio_chunk_samples = int(runtime.audio_chunk_samples)
        self.id = new_id("sess")
        self.settings = SessionSettings()
        self.updated = False
        self.input_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_PENDING_INPUT_ITEMS)
        self.processing_input = False
        self.output_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_OUTBOUND_EVENTS)
        self.last_activity = asyncio.get_running_loop().time()
        self.event_sequence = 0
        # 已经进队列、但模型还没完成的采样数。取出网络包之后仍要计入，否则排队中的特征会绕过空闲上限。
        self.buffered_audio_samples = 0
        self.close_reason = "client_disconnected"
        self.closed = False

    async def open_model(self) -> None:
        """按 session.update 准备这条连接自己的模型状态。"""
        raise NotImplementedError

    async def close_model(self) -> None:
        """丢掉这条连接的模型状态。"""
        raise NotImplementedError

    async def consume_pcm(self, samples: np.ndarray) -> None:
        """处理一段波形。凑满一个模型 chunk 时调用 emit_generation。"""
        raise NotImplementedError

    def session_details(self) -> dict[str, Any]:
        return {}

    def touch(self) -> None:
        self.last_activity = asyncio.get_running_loop().time()

    async def emit(self, event_type: str, **payload: Any) -> None:
        if self.closed:
            return
        event = {
            "type": event_type,
            "event_id": new_id("evt"),
            "sequence": self.event_sequence,
            **payload,
        }
        self.event_sequence += 1
        await self.output_queue.put(event)
        logger.info(f"{payload}, timestamp:{get_time_str()}")
        self.touch()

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

    async def emit_generation(self, result: Any) -> None:
        """页面服务只认整段 chunk 的 delta 和 done。"""
        response_id = new_id("resp")
        token_ids = list(result.token_ids)
        if result.text or token_ids:
            timing: dict[str, float] = {}
            inference_ms = getattr(result, "inference_ms", None)
            prefill_ms = getattr(result, "prefill_ms", None)
            if inference_ms is not None:
                timing["inference_ms"] = float(inference_ms)
            if prefill_ms is not None:
                timing["prefill_ms"] = float(prefill_ms)
            await self.emit(
                "response.output_text.delta",
                response_id=response_id,
                token_id=token_ids[0] if len(token_ids) == 1 else None,
                delta=result.text,
                token_ids=token_ids,
                **timing,
            )
        await self.emit(
            "response.output_text.done",
            response_id=response_id,
            text=result.text,
            token_ids=token_ids,
            finish_reason=result.finish_reason,
        )
        self.complete_audio_chunk(self.audio_chunk_samples)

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

    async def initialize(self, event: SessionUpdateEvent) -> None:
        if self.updated:
            raise ValueError("session.update只能发送一次")
        self.settings = event.session
        await self.open_model()
        self.updated = True
        await self.emit("session.updated", session=self.public_session())

    def public_session(self) -> dict[str, Any]:
        session = {
            "id": self.id,
            "object": "realtime.session",
            "model": str(self.model_path),
            "output_modalities": ["text"],
            "audio_type": self.settings.audio_type,
            "input_audio_format": self.settings.input_audio_format,
            "sample_rate": self.settings.sample_rate,
            "channels": self.settings.channels,
            "max_new_tokens_per_chunk": self.settings.max_new_tokens_per_chunk,
            "idle_timeout": self.idle_timeout_seconds,
        }
        if self.updated:
            session.update(self.session_details())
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
        self.require_updated()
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

    def require_updated(self) -> None:
        if not self.updated:
            raise ValueError("发送音频或对话前请先发送session.update")

    def complete_audio_chunk(self, sample_count: int) -> None:
        if sample_count > self.buffered_audio_samples:
            raise RuntimeError(
                "完成的音频采样数超过尚未完成的输入："
                f"completed={sample_count}, buffered={self.buffered_audio_samples}"
            )
        self.buffered_audio_samples -= sample_count

    async def run_input_actor(self) -> None:
        """从队列取 PCM，交给子类凑满一个模型 chunk 再采样。"""
        while True:
            work = await self.input_queue.get()
            self.processing_input = True
            try:
                if work is self._STOP:
                    return
                await self.consume_pcm(work)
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
            if idle < self.idle_timeout_seconds:
                continue
            self.close_reason = "idle_timeout"
            await self.emit(
                "session.timeout",
                session_id=self.id,
                reason="idle_timeout",
                idle_timeout=self.idle_timeout_seconds,
            )
            await self.output_queue.join()
            with suppress(RuntimeError):
                await self.websocket.close(code=1000, reason="idle_timeout")
            return

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.close_model()
        logger.info(
            f"Realtime session closed: session_id={self.id} reason={self.close_reason}"
        )


def _default_max_new_tokens() -> int:
    return BaseBackend.max_new_tokens


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_type: Literal["pcm"] = "pcm"
    input_audio_format: Literal["pcm_s16le"] = "pcm_s16le"
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    max_new_tokens_per_chunk: int = Field(
        default_factory=_default_max_new_tokens,
        gt=0,
        strict=True,
    )
    instructions: str = ""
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


async def run_reader(websocket: WebSocket, backend: BaseBackend) -> None:
    try:
        while True:
            message = await websocket.receive()
            backend.touch()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("bytes") is not None:
                    backend.require_updated()
                    await backend.enqueue_audio(backend.decode_pcm16(message["bytes"]))
                elif message.get("text") is not None:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("实时事件必须是JSON对象")
                    await backend.handle_client_event(payload)
            except ValidationError as error:
                await backend.emit_error("invalid_event", format_validation_error(error))
            except InputBackpressureError as error:
                # 不能在收包循环里等队列。Uvicorn 把消息交给应用后会暂停传输，
                # 在这里等待的话 pong 也到不了 keepalive。直接拒绝并关掉。
                backend.close_reason = "input_backpressure"
                logger.warning("实时输入队列已满：session_id=%s error=%s", backend.id, error)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        backend.emit_error("input_backpressure", str(error)),
                        timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
                    )
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(backend.output_queue.join(), timeout=1.0)
                with suppress(asyncio.TimeoutError, RuntimeError):
                    await asyncio.wait_for(
                        websocket.close(code=1013, reason="input_backpressure"),
                        timeout=1.0,
                    )
                return
            except (ValueError, TypeError) as error:
                await backend.emit_error("invalid_event", str(error))
            # receive() 在 Uvicorn 已经有帧时会立刻返回。让一下，writer、
            # watchdog 和 WebSocket keepalive 才有机会跑。
            await asyncio.sleep(0)
    except WebSocketDisconnect:
        return


async def run_session(websocket: WebSocket, backend: BaseBackend) -> None:
    reader = asyncio.create_task(run_reader(websocket, backend))
    writer = asyncio.create_task(backend.run_writer())
    actor = asyncio.create_task(backend.run_input_actor())
    watchdog = asyncio.create_task(backend.run_watchdog())
    tasks = (reader, writer, actor, watchdog)
    try:
        await backend.emit("session.created", session=backend.public_session())
        completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in completed:
            task.result()
    except Exception:
        logger.exception(f"实时会话失败：session_id={backend.id}")
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                backend.emit_error("internal_error", "实时会话失败"),
                timeout=OUTBOUND_EVENT_TIMEOUT_SECONDS,
            )
    finally:
        await backend.close()
        for queue in (backend.input_queue, backend.output_queue):
            with suppress(asyncio.QueueFull):
                queue.put_nowait(backend._STOP)
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task


def parse_serve_args(description: str) -> argparse.Namespace:
    """三种后端共用的启动参数，并写到 BaseBackend 上。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--idle_timeout", type=float, default=10)
    parser.add_argument("--max_tokens", type=int, default=10)
    args = parser.parse_args()
    args.model_path = args.model_path.expanduser().resolve()
    if args.workers != 1:
        parser.error("模型在当前进程加载，--workers 只能为 1")
    if args.max_tokens <= 0:
        parser.error("--max_tokens 必须是正整数")
    if args.idle_timeout <= 0:
        parser.error("--idle_timeout 必须大于 0")
    BaseBackend.model_path = args.model_path
    BaseBackend.idle_timeout_seconds = args.idle_timeout
    BaseBackend.max_new_tokens = args.max_tokens
    return args


async def health() -> dict[str, str]:
    return {"status": "ok"}


def mount_realtime(app: FastAPI, endpoint) -> None:
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_websocket_route("/v1/realtime", endpoint)

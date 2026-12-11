"""交互服务：麦克风 PCM 转给推理服务，回复文本送给页面，配置了豆包时再送给 TTS。

推理地址用 ``--backend-url``，端口必须和推理服务的 ``--port`` 一致。
默认 ``ws://127.0.0.1:8001/v1/realtime``。

启动：python server_realtime_interaction.py --port 8002 --backend-url ws://127.0.0.1:8001/v1/realtime
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import re
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from websockets.asyncio.client import ClientConnection, connect

if os.getenv("TTS_APP_ID", "").strip() and os.getenv("TTS_TOKEN", "").strip():
    from tts.doubao.realtime_tts import (
        TTS_AUDIO_FORMAT,
        TTS_SAMPLE_RATE,
        VolcengineTTSClient as RealtimeTTSClient,
        VolcengineTTSConfig as RealtimeTTSConfig,
        VolcengineTTSSession as RealtimeTTSSession,
    )
else:
    TTS_AUDIO_FORMAT = None
    TTS_SAMPLE_RATE = None
    RealtimeTTSClient = None
    RealtimeTTSConfig = None
    RealtimeTTSSession = None


HOST = "0.0.0.0"
PORT = 8002
ASR_URL = "ws://127.0.0.1:8001/v1/realtime"

START_LISTEN = "<START_LISTEN>"
START_SPEAK = "<START_SPEAK>"
CONTINUE_LISTEN = "<CONTINUE_LISTEN>"
CONTINUE_SPEAK = "<CONTINUE_SPEAK>"
BACKCHANNEL = "<BACKCHANNEL>"
EMPTY = "<EMPTY>"
IM_END = "<|im_end|>"
ASR_CONTROL_TOKENS = (
    START_SPEAK,
    CONTINUE_SPEAK,
    START_LISTEN,
    CONTINUE_LISTEN,
    BACKCHANNEL,
    EMPTY,
)
ASR_TRIGGER_TOKENS = (START_LISTEN, START_SPEAK)
ASR_SPEAKER_TOKENS = tuple(f"<speaker_{index}>" for index in range(1, 11))
ASR_SPEAKER_PATTERN = re.compile(f"({'|'.join(re.escape(token) for token in ASR_SPEAKER_TOKENS)})")
ASR_OUTPUT_PATTERN = re.compile(
    f"({'|'.join(re.escape(token) for token in (*ASR_CONTROL_TOKENS, *ASR_SPEAKER_TOKENS, IM_END))})"
)
BACKEND_CONNECT_TIMEOUT = 10.0
IDLE_TIMEOUT_SECONDS = 10.0
WATCHDOG_INTERVAL_SECONDS = 0.25
MAX_OUTBOUND_EVENTS = 4096
FRONTEND_DIR = Path(__file__).resolve().with_name("html")
FRONTEND_PATH = FRONTEND_DIR / "main.html"
DEFAULT_SYSTEM_PROMPT_PATH = FRONTEND_DIR / "default_system_prompt.md"

logger = logging.getLogger("uvicorn.error")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"

def with_english_trailing_space(text: str) -> str:
    """chunk 文本以英文字母结尾时补一个空格，页面拼接后才不会把英文词粘在一起。"""
    if text and text[-1].isascii() and text[-1].isalpha():
        return text + " "
    return text

def get_time_str() -> str:
    """返回精确到毫秒的当前北京时间，如：2026:08:31:12:01:12:123"""
    beijing_timezone = timezone(timedelta(hours=8))
    return datetime.now(beijing_timezone).strftime("%Y:%m:%d:%H:%M:%S:%f")[:-3]

@dataclass(frozen=True)
class RealtimeConfig:
    tts: Any = None
    backend_url: str = ASR_URL
    idle_timeout: float = IDLE_TIMEOUT_SECONDS


DEFAULT_CONFIG = RealtimeConfig(
    tts=RealtimeTTSConfig() if RealtimeTTSConfig is not None else None,
)


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_type: Literal["pcm", "base64"] = "base64"
    input_audio_format: Literal["pcm_s16le"] = "pcm_s16le"
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    max_new_tokens_per_chunk: int = Field(default=10, gt=0, strict=True)
    instructions: str = ""
    max_tokens: int = Field(default=1024, gt=0, strict=True)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class SessionUpdateEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["session.update"]
    event_id: str | None = None
    session: SessionSettings


class AudioAppendEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["input_audio_buffer.append"]
    event_id: str | None = None
    audio: str = Field(min_length=1)


@dataclass(frozen=True)
class OutboundEvent:
    payload: dict[str, Any]
    response_epoch: int | None = None


class RealtimeSession:
    _STOP = object()

    def __init__(self, websocket: WebSocket, config: RealtimeConfig) -> None:
        self.websocket = websocket
        self.config = config
        self.id = new_id("sess")
        self.settings = SessionSettings()
        self.updated = False
        self.initializing = False
        self.closed = False
        self.close_reason = "client_disconnected"
        self.last_activity = asyncio.get_running_loop().time()
        # 事件序列号
        self.event_sequence = 0
        self.output_queue: asyncio.Queue[OutboundEvent | object] = asyncio.Queue(
            maxsize=MAX_OUTBOUND_EVENTS
        )

        self.backend: ClientConnection | None = None
        self.backend_send_lock = asyncio.Lock()
        self.tts = RealtimeTTSClient(config.tts) if config.tts is not None else None
        # 流式接收asr内容task
        self.asr_receiver_task: asyncio.Task[None] | None = None
        # 保存去除控制token后的speaker token和正文
        self.asr_text: list[str] = []
        # interaction模型当前输出内容属于ASR还是回复，处理流式返回的asr内容
        self.asr_output_target: Literal["asr", "response"] | None = None
        # 交互模型自己产出的回复文本；run_tts 从这里取走再发给前端和 TTS
        self.response_queue: asyncio.Queue[str | None] = asyncio.Queue()
        # <BACKCHANNEL> 短应答进行中：不占说话权、不写入对话历史
        self.backchannel_active = False

        # 响应的次数索引，用于过期历史信息，实现打断
        self.response_epoch = 0
        # START_LISTEN 之后 TTS 可能还在播。必须按顺序看到
        # <speaker_x>、用户文本、<CONTINUE_LISTEN> 才取消一次。
        # 0 空，1 已见 speaker，2 已见 speaker 和文本。
        self.listen_playback_open = False
        self.playback_cancel_sent = False
        self.barge_pattern = 0
        # llm流式输出的task
        self.active_response_task: asyncio.Task[None] | None = None
        self.active_response_id: str | None = None
        self.response_cleanup_tasks: set[asyncio.Task[None]] = set()

    @staticmethod
    def decode_base64_audio(payload: str) -> bytes:
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("音频不是有效的Base64") from error

    @staticmethod
    def validate_pcm(audio: bytes) -> bytes:
        if not audio:
            raise ValueError("音频不能为空")
        if len(audio) % 2:
            raise ValueError("pcm_s16le音频的字节数必须为偶数")
        return audio

    def touch(self) -> None:
        self.last_activity = asyncio.get_running_loop().time()

    def append_response(self, text: str | None) -> None:
        '''把回复文本送进当前轮次；None 表示这段回复结束'''
        if text:
            text = with_english_trailing_space(text)
        self.response_queue.put_nowait(text)

    def clear_response(self) -> None:
        '''打断或换轮次时丢掉尚未消费的回复文本'''
        self.response_queue = asyncio.Queue()

    async def emit(
        self,
        event_type: str,
        *,
        response_epoch: int | None = None,
        **payload: Any,
    ) -> None:
        '''把需要发送的消息保存到队列里面'''
        if self.closed:
            return
        event = {
            "type": event_type,
            "event_id": new_id("evt"),
            **payload,
        }
        await self.output_queue.put(
            OutboundEvent(payload=event, response_epoch=response_epoch)
        )
    
    async def emit_error(
        self,
        code: str,
        message: str,
        *,
        response_epoch: int | None = None,
        response_id: str | None = None,
    ) -> None:
        await self.emit(
            "error",
            response_epoch=response_epoch,
            error={
                "type": "server_error",
                "code": code,
                "message": message,
                "response_id": response_id,
            },
        )

    async def initialize(self, event: SessionUpdateEvent) -> None:
        '''初始化信息python的__init__函数里面不能await，所以只能用户来触发'''
        if self.updated:
            raise ValueError("session.update只能发送一次")
        self.settings = event.session
        asr_settings = {
            "type": "realtime",
            "instructions": self.settings.instructions,
            "output_modalities": ["text"],
            "max_output_tokens": self.settings.max_new_tokens_per_chunk,
            "temperature": self.settings.temperature,
            "audio": {
                "input": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": self.settings.sample_rate,
                    },
                },
            },
        }
        self.initializing = True
        try:
            try:
                async with asyncio.TaskGroup() as task_group:
                    task_group.create_task(self.connect_backend(asr_settings))
                    if self.tts is not None:
                        task_group.create_task(self.tts.connect())
            except BaseException:
                closers = [self.close_backend()]
                if self.tts is not None:
                    closers.append(self.tts.close())
                await asyncio.gather(*closers, return_exceptions=True)
                raise
        finally:
            self.initializing = False

        self.updated = True
        # 启动asr数据接收task
        self.asr_receiver_task = asyncio.create_task(self.run_asr_receiver())
        await self.emit("session.updated", session=self.public_session())

    def public_session(self) -> dict[str, Any]:
        '''返回当前session信息'''
        session = {
            "id": self.id,
            "object": "realtime.session",
            "model": "none",
            "output_modalities": ["text"] if self.tts is None else ["text", "audio"],
            "audio_type": self.settings.audio_type,
            "input_audio_format": self.settings.input_audio_format,
            "input_audio_sample_rate": self.settings.sample_rate,
            "input_audio_channels": self.settings.channels,
            "max_new_tokens_per_chunk": self.settings.max_new_tokens_per_chunk,
            "max_tokens": self.settings.max_tokens,
            "idle_timeout": self.config.idle_timeout,
        }
        if self.tts is not None:
            session["output_audio_format"] = TTS_AUDIO_FORMAT
            session["output_audio_sample_rate"] = TTS_SAMPLE_RATE
            session["voice"] = self.config.tts.speaker
        return session

    async def handle_client_event(self, payload: dict[str, Any]) -> None:
        '''处理收到的文本信息，可能是base64 audio，也可能是text信息'''
        event_type = payload.get("type")
        if event_type == "session.update":
            await self.initialize(SessionUpdateEvent.model_validate(payload))
            return
        # 收到client音频信息
        if event_type == "input_audio_buffer.append":
            self.require_updated()
            if self.settings.audio_type != "base64":
                raise ValueError("input_audio_buffer.append要求audio_type='base64'")
            event = AudioAppendEvent.model_validate(payload)
            await self.send_audio(self.decode_base64_audio(event.audio))
            return
        raise ValueError(f"不支持的实时事件类型：{event_type!r}")

    async def connect_backend(self, settings: dict[str, Any]) -> None:
        """连上推理服务，完成 session.created / session.update。"""
        if self.backend is not None:
            raise RuntimeError("推理连接已初始化，禁止重复websocket连接")
        websocket = await connect(
            self.config.backend_url,
            open_timeout=BACKEND_CONNECT_TIMEOUT,
            max_size=None,
            ping_interval=None,
        )
        self.backend = websocket
        created = self.decode_backend_event(
            await asyncio.wait_for(websocket.recv(), timeout=BACKEND_CONNECT_TIMEOUT)
        )
        self.require_backend_event(created, "session.created")
        await websocket.send(
            json.dumps(
                {"type": "session.update", "session": settings},
                ensure_ascii=False,
            )
        )
        updated = self.decode_backend_event(
            await asyncio.wait_for(websocket.recv(), timeout=BACKEND_CONNECT_TIMEOUT)
        )
        if updated.get("type") == "error":
            raise RuntimeError(f"推理服务拒绝session.update：{updated.get('error')!r}")
        self.require_backend_event(updated, "session.updated")

    @staticmethod
    def decode_backend_event(message: str | bytes) -> dict[str, Any]:
        if not isinstance(message, str):
            raise RuntimeError("推理服务返回的message不是str")
        payload = json.loads(message)
        if not isinstance(payload, dict):
            raise RuntimeError("推理服务返回的JSON不是对象")
        return payload

    @staticmethod
    def require_backend_event(event: dict[str, Any], expected_type: str) -> None:
        actual_type = event.get("type")
        if actual_type != expected_type:
            raise RuntimeError(f"期望推理事件{expected_type!r}，实际为{actual_type!r}")

    def require_backend(self) -> ClientConnection:
        if self.backend is None:
            raise RuntimeError("推理连接尚未初始化")
        return self.backend

    async def close_backend(self) -> None:
        websocket, self.backend = self.backend, None
        if websocket is not None:
            await websocket.close()

    async def send_audio(self, audio: bytes) -> None:
        """传入 pcm，立刻整包转给推理服务。模型自己凑满一个 chunk 再采样。"""
        self.require_updated()
        audio = self.validate_pcm(audio)
        payload = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(audio).decode("ascii"),
        }
        async with self.backend_send_lock:
            await self.require_backend().send(json.dumps(payload))
        self.touch()

    def require_updated(self) -> None:
        if not self.updated:
            raise ValueError("发送音频前请先发送session.update")

    async def run_asr_receiver(self) -> None:
        '''持续接受asr的结果'''
        backend = self.require_backend()
        try:
            while True:
                await self.handle_asr_event(
                    self.decode_backend_event(await backend.recv())
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception(f"ASR上游异常：session_id={self.id}")
            self.close_reason = "asr_upstream_error"
            await self.emit_error("asr_upstream_error", str(error))
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.output_queue.join(), timeout=1.0)
            with suppress(RuntimeError):
                await self.websocket.close(code=1011, reason="asr_upstream_error")

    async def handle_asr_event(self, event: dict[str, Any]) -> None:
        '''处理收到的asr内容'''
        event_type = event.get("type")
        if event_type == "error":
            raise RuntimeError(f"ASR上游错误：{event.get('error')!r}")
        if event_type == "response.output_text.done":
            self._finish_backchannel_if_active()
            self.asr_output_target = None
            return
        if event_type != "response.output_text.delta":
            return

        response_id = str(event.get("response_id", ""))
        delta = str(event.get("delta", ""))
        if not delta:
            return
        logger.info(f"[asr output]:{delta}, timestamp:{get_time_str()}")
        await self.handle_interaction_asr_delta(response_id, event, delta)
    
    def _finish_backchannel_if_active(self) -> None:
        '''结束当前 backchannel 文本流，让 TTS session 收尾'''
        if not self.backchannel_active:
            return
        self.append_response(None)
        self.backchannel_active = False

    async def handle_interaction_asr_delta(
        self,
        response_id: str,
        event: dict[str, Any],
        delta: str,
    ) -> None:
        '''区分interaction模型输出的ASR文本、控制信号和回复文本'''
        for part in ASR_OUTPUT_PATTERN.split(delta):
            if not part:
                continue
            if part in ASR_SPEAKER_TOKENS:
                self._finish_backchannel_if_active()
                self.asr_output_target = "asr"
                self.asr_text.append(part)
                if self.listen_playback_open and not self.playback_cancel_sent:
                    self.barge_pattern = 1
                await self.emit(
                    "conversation.item.input_audio_transcription.delta",
                    asr_response_id=response_id,
                    token_id=event.get("token_id"),
                    delta=part,
                )
                continue
            if part in ASR_CONTROL_TOKENS or part == IM_END:
                # 控制token原样发给client便于前端显示；IM_END只用于内部轮次结束
                if part != IM_END:
                    await self.emit(
                        "conversation.item.input_audio_transcription.delta",
                        asr_response_id=response_id,
                        token_id=event.get("token_id"),
                        delta=part,
                        timestamp=get_time_str(),
                    )
                if part == BACKCHANNEL:
                    self.barge_pattern = 0
                    await self._begin_tts_response(backchannel=True)
                    self.asr_output_target = "response"
                    self.backchannel_active = True
                    continue
                if part in (START_SPEAK, CONTINUE_SPEAK):
                    self.barge_pattern = 0
                    self._finish_backchannel_if_active()
                    self.asr_output_target = "response"
                else:
                    self._finish_backchannel_if_active()
                    self.asr_output_target = None
                if part in ASR_TRIGGER_TOKENS:
                    await self.handle_asr_control(response_id, part)
                if part == CONTINUE_LISTEN:
                    await self.maybe_cancel_playback(response_id)
                    self.barge_pattern = 0
                continue
            if self.asr_output_target == "asr":
                part = with_english_trailing_space(part)
                self.asr_text.append(part)
                if self.barge_pattern == 1:
                    self.barge_pattern = 2
                await self.emit(
                    "conversation.item.input_audio_transcription.delta",
                    asr_response_id=response_id,
                    token_id=event.get("token_id"),
                    delta=part,
                )
            elif self.asr_output_target == "response":
                self.append_response(part)

    def format_asr_transcript(self) -> str:
        '''按照speaker合并当前缓存的ASR文本
        : return :
            speaker_1：说的话1
            speaker_2：说的话2
        '''
        text = "".join(self.asr_text)
        for token in (*ASR_CONTROL_TOKENS, IM_END):
            text = text.replace(token, "")
        if not text.strip():
            return ""

        segments: list[tuple[str | None, str]] = []
        current_speaker: str | None = None
        current_text = ""
        for part in ASR_SPEAKER_PATTERN.split(text):
            if not part:
                continue
            if part in ASR_SPEAKER_TOKENS:
                if part == current_speaker:
                    continue
                if current_text.strip():
                    segments.append((current_speaker, current_text.strip()))
                current_speaker = part
                current_text = ""
                continue
            current_text += part
        if current_text.strip():
            segments.append((current_speaker, current_text.strip()))

        lines = []
        for speaker, content in segments:
            if speaker is None:
                lines.append(content)
            else:
                lines.append(f"{speaker[1:-1]}：{content}")
        return "\n".join(lines)

    async def maybe_cancel_playback(self, response_id: str) -> None:
        '''刚按顺序见过 <speaker_x> 和用户文本，这个 <CONTINUE_LISTEN> 才停播。'''
        if not self.listen_playback_open or self.playback_cancel_sent:
            return
        if self.barge_pattern != 2:
            return
        self.playback_cancel_sent = True
        await self.emit(
            "input_audio_buffer.speech_started",
            asr_response_id=response_id,
        )
        await self.cancel_active_response("barge_in")

    async def handle_asr_control(self, response_id: str, control: str) -> None:
        '''处理asr的控制信号'''
        transcript = self.format_asr_transcript()
        if control == START_LISTEN:
            self.playback_cancel_sent = False
            self.listen_playback_open = True
            self.barge_pattern = 0
            if not transcript:
                # 没有新的用户文本，表示当前这轮回复结束
                self.append_response(None)
            return

        if control == START_SPEAK:
            # ! start_speak并且有asr文本缓存表示要说话了，即final
            # 清空当前轮次缓存
            self.playback_cancel_sent = False
            self.listen_playback_open = False
            self.barge_pattern = 0
            self.asr_text.clear()
            if transcript:
                await self.emit(
                    "input_audio_buffer.speech_stopped",
                    asr_response_id=response_id,
                )
                await self.emit(
                    "conversation.item.input_audio_transcription.completed",
                    transcript=transcript,
                )
                await self._begin_tts_response(backchannel=False)

    async def _begin_tts_response(self, *, backchannel: bool) -> None:
        '''停掉上一轮，再开一轮 TTS。backchannel 不占说话权。'''
        await self.cancel_active_response("backchannel" if backchannel else "superseded")
        self.response_epoch += 1
        response_id = new_id("resp")
        self.active_response_id = response_id
        response: dict[str, Any] = {
            "id": response_id,
            "session_id": self.id,
            "status": "in_progress",
        }
        if backchannel:
            response["backchannel"] = True
            logger.info(
                "backchannel response started: session_id=%s response_id=%s",
                self.id,
                response_id,
            )
        await self.emit(
            "response.created",
            response_epoch=self.response_epoch,
            response=response,
        )
        self.active_response_task = asyncio.create_task(
            self.run_tts(response_id, self.response_epoch, backchannel=backchannel)
        )

    async def cancel_active_response(self, reason: str) -> None:
        '''打断当前 TTS。没有进行中的回复时不增加 epoch。'''
        self.backchannel_active = False
        self.clear_response()
        task = self.active_response_task
        response_id = self.active_response_id
        running = task is not None and not task.done()
        self.active_response_task = None
        if not running and response_id is None:
            return
        self.response_epoch += 1
        self.active_response_id = None
        if task is not None and running:
            task.cancel()
            self.response_cleanup_tasks.add(task)
            task.add_done_callback(self.response_cleanup_tasks.discard)
        if not self.closed:
            await self.emit(
                "response.cancelled",
                response={
                    "id": response_id,
                    "status": "cancelled",
                    "reason": reason,
                },
            )
        if running:
            await asyncio.sleep(0)

    async def run_tts(
        self,
        response_id: str,
        epoch: int,
        *,
        backchannel: bool = False,
    ) -> None:
        '''消费交互模型的回复文本，推给前端并送给 TTS。backchannel=True 时只播短应答'''
        output_item_id = new_id("item")
        # 保存全部返回的text
        text_parts: list[str] = []
        token_index = 0
        audio_task: asyncio.Task[None] | None = None
        tts_session: Any = None
        try:
            if self.tts is not None:
                tts_session = await self.tts.start_session()
                audio_task = asyncio.create_task(
                    self.forward_tts_audio(tts_session, response_id, epoch)
                )
            # start_session 期间到达的文本留在当时的队列里，这里再绑定
            response_queue = self.response_queue
            while True:
                delta = await response_queue.get()
                if delta is None:
                    break
                if epoch != self.response_epoch:
                    raise asyncio.CancelledError
                delta = delta.replace(IM_END, "")
                if not delta:
                    continue
                text_parts.append(delta)
                await self.emit(
                    "response.output_text.delta",
                    response_epoch=epoch,
                    response_id=response_id,
                    item_id=output_item_id,
                    token_index=token_index,
                    delta=delta,
                )
                token_index += 1
                if tts_session is not None:
                    await tts_session.send_text(delta)
            if tts_session is not None:
                await tts_session.finish()
                if audio_task is not None:
                    await audio_task
            if epoch != self.response_epoch:
                raise asyncio.CancelledError

            text = "".join(text_parts)
            await self.emit(
                "response.output_text.done", response_epoch=epoch,
                response_id=response_id, item_id=output_item_id, text=text,
            )
            if tts_session is not None:
                await self.emit(
                    "response.output_audio.done", response_epoch=epoch,
                    response_id=response_id, format=TTS_AUDIO_FORMAT,
                    sample_rate=TTS_SAMPLE_RATE,
                )
            await self.emit(
                "response.done",
                response_epoch=epoch,
                response={
                    "id": response_id, "output_item_id": output_item_id,
                    "status": "completed",
                    **({"backchannel": True} if backchannel else {}),
                },
            )
        except asyncio.CancelledError:
            if tts_session is not None:
                await tts_session.cancel()
            raise
        except Exception as error:
            if tts_session is not None:
                await tts_session.cancel()
            logger.exception(f"实时响应失败：session_id={self.id} response_id={response_id}")
            if epoch == self.response_epoch:
                await self.emit_error(
                    "response_generation_error", str(error),
                    response_epoch=epoch, response_id=response_id,
                )
                await self.emit(
                    "response.done",
                    response_epoch=epoch,
                    response={
                        "id": response_id,
                        "output_item_id": output_item_id,
                        "status": "failed",
                    },
                )
        finally:
            if audio_task is not None and not audio_task.done():
                audio_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await audio_task
            current_task = asyncio.current_task()
            if self.active_response_task is current_task:
                self.active_response_task = None

    async def forward_tts_audio(
        self,
        tts_session: "RealtimeTTSSession",
        response_id: str,
        epoch: int,
    ) -> None:
        '''持续获取tts返回的audio信息并发送到客户端'''
        audio_index = 0
        # 流式yield读取
        async for audio in tts_session.audio_chunks():
            if epoch != self.response_epoch:
                raise asyncio.CancelledError
            await self.emit(
                "response.output_audio.delta",
                response_epoch=epoch,
                response_id=response_id,
                audio_index=audio_index,
                audio=base64.b64encode(audio).decode("ascii"),
                format=TTS_AUDIO_FORMAT,
                sample_rate=TTS_SAMPLE_RATE,
            )
            audio_index += 1

    async def run_writer(self) -> None:
        '''将队列里面的消息发送给client'''
        try:
            while True:
                # 持续读取输出队列
                outbound = await self.output_queue.get()
                try:
                    if outbound is self._STOP:
                        return
                    if not isinstance(outbound, OutboundEvent):
                        continue
                    if (
                        outbound.response_epoch is not None
                        and outbound.response_epoch != self.response_epoch
                    ):
                        continue
                    # 信息序号
                    outbound.payload["sequence"] = self.event_sequence
                    self.event_sequence += 1
                    # 发送给client
                    await self.websocket.send_json(outbound.payload)
                    if outbound.payload["type"] == "response.done":
                        response = outbound.payload.get("response", {})
                        if response.get("id") == self.active_response_id:
                            self.active_response_id = None
                    self.touch()
                finally:
                    self.output_queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(f"实时写入失败：session_id={self.id}")
            self.close_reason = "writer_error"
            with suppress(Exception):
                await self.websocket.close(code=1011, reason="writer_error")
            raise

    async def run_watchdog(self) -> None:
        '''超时判断'''
        while not self.closed:
            await asyncio.sleep(WATCHDOG_INTERVAL_SECONDS)
            if self.initializing:
                continue
            if (
                self.active_response_task is not None
                and not self.active_response_task.done()
            ):
                continue
            idle = asyncio.get_running_loop().time() - self.last_activity
            if idle < self.config.idle_timeout:
                continue
            self.close_reason = "idle_timeout"
            await self.emit(
                "session.timeout", session_id=self.id,
                reason="idle_timeout", idle_timeout=self.config.idle_timeout,
            )
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.output_queue.join(), timeout=1.0)
            with suppress(RuntimeError):
                await self.websocket.close(code=1000, reason="idle_timeout")
            return

    async def close(self, reason: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        if reason is not None:
            self.close_reason = reason
        self.response_epoch += 1
        task = self.active_response_task
        if task is not None and not task.done():
            task.cancel()
        pending_responses = set(self.response_cleanup_tasks)
        if task is not None:
            pending_responses.add(task)
        if pending_responses:
            await asyncio.gather(*pending_responses, return_exceptions=True)
        if self.asr_receiver_task is not None:
            self.asr_receiver_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self.asr_receiver_task
        closers = [self.close_backend()]
        if self.tts is not None:
            closers.append(self.tts.close())
        results = await asyncio.gather(*closers, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                logger.warning(f"实时上游关闭失败：session_id={self.id} error={result!r}")
        logger.info(f"Realtime session closed: session_id={self.id} reason={self.close_reason}")


async def frontend() -> FileResponse:
    return FileResponse(FRONTEND_PATH, headers={"Cache-Control": "no-store"})


async def prompt_options() -> dict[str, list[dict[str, str]]]:
    return {
        "system_prompt": [
            {
                "name": DEFAULT_SYSTEM_PROMPT_PATH.name,
                "content": DEFAULT_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8"),
            }
        ],
    }


async def health() -> dict[str, str]:
    return {"status": "ok"}


async def realtime_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    session = RealtimeSession(websocket, DEFAULT_CONFIG)
    writer = asyncio.create_task(session.run_writer())
    watchdog = asyncio.create_task(session.run_watchdog())
    await session.emit("session.created", session=session.public_session())
    try:
        while True:
            message = await websocket.receive()
            session.touch()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("bytes") is not None:
                    if session.settings.audio_type != "pcm":
                        raise ValueError("二进制音频帧要求audio_type='pcm'")
                    await session.send_audio(message["bytes"])
                elif message.get("text") is not None:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("实时事件必须是JSON对象")
                    await session.handle_client_event(payload)
            except ValidationError as error:
                await session.emit_error("invalid_event", str(error))
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                await session.emit_error("invalid_event", str(error))
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception(f"实时会话失败：session_id={session.id}")
        with suppress(Exception):
            await session.emit_error("internal_error", "实时会话失败")
            await asyncio.wait_for(session.output_queue.join(), timeout=1.0)
    finally:
        try:
            await session.close()
        finally:
            with suppress(asyncio.QueueFull):
                session.output_queue.put_nowait(session._STOP)
            writer.cancel()
            watchdog.cancel()
            for task in (writer, watchdog):
                with suppress(asyncio.CancelledError, Exception):
                    await task


app = FastAPI(title="StreamVAD ASR + LLM + TTS Realtime Server")
app.add_api_route("/", frontend, methods=["GET"], include_in_schema=False)
app.add_api_route(
    "/prompt-options", prompt_options, methods=["GET"], include_in_schema=False,
)
app.add_api_route("/health", health, methods=["GET"])
app.add_api_websocket_route("/v1/realtime", realtime_endpoint)


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Start the ASR + LLM + TTS realtime server.")
    parser.add_argument("--host", default=HOST, help=f"Listen host (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"Listen port (default: {PORT})")
    parser.add_argument(
        "--backend-url",
        default=ASR_URL,
        help=f"推理服务 WebSocket，端口要和推理进程的 --port 一致 (default: {ASR_URL})",
    )
    args = parser.parse_args()
    DEFAULT_CONFIG = RealtimeConfig(
        tts=DEFAULT_CONFIG.tts,
        backend_url=args.backend_url,
        idle_timeout=DEFAULT_CONFIG.idle_timeout,
    )
    logger.info("页面服务 %s:%s，推理服务 %s", args.host, args.port, args.backend_url)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
    )

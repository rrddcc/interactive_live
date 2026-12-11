"""Volcengine TTS V3 bidirectional WebSocket protocol client."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import ssl
import struct
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import jieba
from websockets.asyncio.client import ClientConnection, connect

jieba.initialize()


START_CONNECTION = 1
FINISH_CONNECTION = 2
START_SESSION = 100
CANCEL_SESSION = 101
FINISH_SESSION = 102
TASK_REQUEST = 200

CONNECTION_STARTED = 50
CONNECTION_FAILED = 51
CONNECTION_FINISHED = 52
SESSION_STARTED = 150
SESSION_CANCELED = 151
SESSION_FINISHED = 152
SESSION_FAILED = 153
TTS_RESPONSE = 352

FULL_CLIENT_REQUEST = 0x1
AUDIO_ONLY_RESPONSE = 0xB
ERROR_RESPONSE = 0xF
TTS_AUDIO_FORMAT = "pcm"
TTS_SAMPLE_RATE = 24000
TTS_RESOURCE_ID = "seed-tts-2.0"
TTS_URL = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
TTS_SPEAKER = "zh_female_vv_uranus_bigtts"


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}")
    return value


TTS_APP_ID = _required_env("TTS_APP_ID")
TTS_TOKEN = _required_env("TTS_TOKEN")

# 距上一次收到文本超过该秒数，视为「用户说完、模型刚开始吐字」的首包
FORCE_PERIOD_IDLE_SECONDS = 2.0
# 词边界前缀至少该字/词数才插入句号（火山需约 2 字 + 句末标点才流式出音频）
FORCE_PERIOD_MIN_UNITS = 2
# 已有停顿标点时优先在其后插句号，避免「嗯，听」被收成「嗯，听。」
_FORCE_PERIOD_PAUSE_MARKS = frozenset("，、；;,")
# 非首包：将这些标点统一替换为句号，便于火山按句切分出音频
_PUNCT_TO_PERIOD = str.maketrans(
    {
        "，": "。",
        "、": "。",
        "；": "。",
        ";": "。",
        "：": "。",
        ":": "。",
        "？": "。",
        "?": "。",
        "！": "。",
        "!": "。",
        ",": "。",
        ".": "。",
        "…": "。",
        "—": "。",
        "～": "。",
        "~": "。",
    }
)
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD = re.compile(r"[A-Za-z0-9]+")


def count_text_units(text: str) -> int:
    """统计用于强插句号的内容量：每个汉字计 1，每个英文/数字词计 1。"""
    cjk = len(_CJK_CHAR.findall(text))
    latin = len(_LATIN_WORD.findall(text))
    return cjk + latin


def replace_punctuation_with_period(text: str) -> str:
    """将常见标点替换为句号；已是句号的保持不变。"""
    return text.translate(_PUNCT_TO_PERIOD)


def insert_force_period_at_word_boundary(text: str) -> str | None:
    """首包 jieba 分词，在词边界插入句号；其余原文仍留在同包。

    优先在已有逗号等停顿标点后插入，例如「嗯，听」→「嗯，。听」；
    否则在最早达到字数阈值的词边界插入，例如「智能助」→「智能。助」。
    """
    words = [w for w in jieba.lcut(text) if w]
    if not words:
        return None

    # 1) 已有停顿标点：紧跟其后插句号（避免「嗯，听。」这种跨逗号收束）
    prefix = ""
    for index, word in enumerate(words):
        prefix += word
        if word in _FORCE_PERIOD_PAUSE_MARKS:
            return prefix + "。" + "".join(words[index + 1 :])

    # 2) 无停顿标点：在最早够字数的词边界插句号
    prefix = ""
    for index, word in enumerate(words):
        prefix += word
        if count_text_units(prefix) >= FORCE_PERIOD_MIN_UNITS:
            return prefix + "。" + "".join(words[index + 1 :])
    return None


logger = logging.getLogger("uvicorn.error")


def _tts_ssl_context() -> ssl.SSLContext | bool:
    """默认校验证书；设 TTS_SSL_VERIFY=0 可跳过（公司代理自签证书场景）。"""
    verify = os.getenv("TTS_SSL_VERIFY", "1").strip().lower()
    if verify in {"0", "false", "no", "off"}:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    return True


@dataclass(frozen=True)
class VolcengineTTSConfig:
    app_id: str = TTS_APP_ID
    access_key: str = field(default=TTS_TOKEN, repr=False)
    resource_id: str = TTS_RESOURCE_ID
    url: str = TTS_URL
    speaker: str = TTS_SPEAKER
    connect_timeout: float = 10.0
    cancel_timeout: float = 1.0
    response_timeout: float = 60.0


@dataclass(frozen=True)
class V3Frame:
    message_type: int
    event: int
    identifier: str
    payload: bytes
    is_audio: bool
    error_code: int = 0


class VolcengineV3Codec:
    @staticmethod
    def build_client_frame(
        event: int,
        *,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> bytes:
        header = bytes([0x11, 0x14, 0x10, 0x00])
        event_bytes = struct.pack(">i", event)
        payload_bytes = json.dumps(
            payload or {},
            ensure_ascii=False,
        ).encode("utf-8")
        payload_size = struct.pack(">I", len(payload_bytes))
        if session_id is None:
            return header + event_bytes + payload_size + payload_bytes
        session = session_id.encode("utf-8")
        return (
            header
            + event_bytes
            + struct.pack(">I", len(session))
            + session
            + payload_size
            + payload_bytes
        )

    @classmethod
    def parse_server_frame(cls, data: bytes) -> V3Frame:
        if len(data) < 4:
            raise RuntimeError("TTS服务返回的帧头不完整")
        message_type = (data[1] >> 4) & 0xF
        flags = data[1] & 0xF
        if message_type == ERROR_RESPONSE:
            if len(data) < 12:
                raise RuntimeError("TTS服务返回的错误帧不完整")
            error_code = struct.unpack(">I", data[4:8])[0]
            payload_size = struct.unpack(">I", data[8:12])[0]
            cls.require_size(data, 12, payload_size)
            return V3Frame(
                message_type=message_type,
                event=0,
                identifier="",
                payload=data[12 : 12 + payload_size],
                is_audio=False,
                error_code=error_code,
            )

        offset = 4
        event = 0
        identifier = ""
        if flags & 0x4:
            cls.require_size(data, offset, 4)
            event = struct.unpack(">i", data[offset : offset + 4])[0]
            offset += 4
            cls.require_size(data, offset, 4)
            identifier_size = struct.unpack(">I", data[offset : offset + 4])[0]
            offset += 4
            cls.require_size(data, offset, identifier_size)
            identifier = data[offset : offset + identifier_size].decode(
                "utf-8",
                errors="replace",
            )
            offset += identifier_size

        cls.require_size(data, offset, 4)
        payload_size = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        cls.require_size(data, offset, payload_size)
        return V3Frame(
            message_type=message_type,
            event=event,
            identifier=identifier,
            payload=data[offset : offset + payload_size],
            is_audio=message_type == AUDIO_ONLY_RESPONSE,
        )

    @staticmethod
    def require_size(data: bytes, offset: int, size: int) -> None:
        if size < 0 or len(data) < offset + size:
            raise RuntimeError("TTS服务返回的二进制帧不完整")


class VolcengineTTSClient:
    """One persistent Volcengine connection, shared by serial TTS sessions."""

    def __init__(self, config: VolcengineTTSConfig) -> None:
        self.config = config
        self.websocket: ClientConnection | None = None
        self.send_lock = asyncio.Lock()
        self.connect_lock = asyncio.Lock()
        self.session_lock = asyncio.Lock()
        self.active_session: VolcengineTTSSession | None = None

    async def connect(self) -> None:
        async with self.connect_lock:
            if self.websocket is not None and self.websocket.close_code is None:
                return
            if self.websocket is not None:
                await self.websocket.close()
                self.websocket = None
            headers = {
                "X-Api-App-Id": self.config.app_id,
                "X-Api-Access-Key": self.config.access_key,
                "X-Api-Resource-Id": self.config.resource_id,
                "X-Api-Connect-Id": uuid.uuid4().hex,
            }
            try:
                self.websocket = await connect(
                    self.config.url,
                    additional_headers=headers,
                    open_timeout=self.config.connect_timeout,
                    max_size=None,
                    ssl=_tts_ssl_context(),
                )
                log_id = self.websocket.response.headers.get("X-Tt-Logid", "")
                logger.info(f"Volcengine TTS connection established: log_id={log_id}")
                await self.send_frame(START_CONNECTION)
                frame = await self.receive_frame(self.config.connect_timeout)
                self.raise_for_failure(frame)
                self.require_event(frame, CONNECTION_STARTED)
            except BaseException:
                websocket, self.websocket = self.websocket, None
                if websocket is not None:
                    await websocket.close()
                raise

    async def start_session(self) -> VolcengineTTSSession:
        await self.session_lock.acquire()
        try:
            await self.connect()
            session = VolcengineTTSSession(
                self,
                uuid.uuid4().hex,
                uuid.uuid4().hex,
            )
            self.active_session = session
            await self.send_frame(
                START_SESSION,
                session_id=session.id,
                payload=session.build_request(START_SESSION),
            )
            frame = await self.receive_frame(self.config.connect_timeout)
            self.raise_for_failure(frame)
            self.require_session(frame, session.id)
            self.require_event(frame, SESSION_STARTED)
            session.started = True
            return session
        except BaseException:
            await self.abort_connection()
            if self.session_lock.locked():
                self.session_lock.release()
            raise

    def release_session(self, session: VolcengineTTSSession) -> None:
        if self.active_session is session:
            self.active_session = None
            if self.session_lock.locked():
                self.session_lock.release()

    async def send_frame(
        self,
        event: int,
        *,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        websocket = self.require_websocket()
        frame = VolcengineV3Codec.build_client_frame(
            event,
            session_id=session_id,
            payload=payload,
        )
        async with self.send_lock:
            await websocket.send(frame)

    async def receive_frame(self, timeout: float) -> V3Frame:
        websocket = self.require_websocket()
        message = await asyncio.wait_for(websocket.recv(), timeout=timeout)
        if not isinstance(message, bytes):
            raise RuntimeError("TTS服务返回了文本帧")
        return VolcengineV3Codec.parse_server_frame(message)

    def require_websocket(self) -> ClientConnection:
        if self.websocket is None:
            raise RuntimeError("TTS WebSocket尚未连接")
        return self.websocket

    async def abort_connection(self) -> None:
        websocket, self.websocket = self.websocket, None
        if websocket is not None:
            await websocket.close()
        if self.active_session is not None:
            self.active_session.mark_terminal()

    async def close(self) -> None:
        if self.active_session is not None:
            await self.active_session.cancel()
        websocket, self.websocket = self.websocket, None
        if websocket is None:
            return
        try:
            async with self.send_lock:
                await websocket.send(
                    VolcengineV3Codec.build_client_frame(FINISH_CONNECTION)
                )
            message = await asyncio.wait_for(
                websocket.recv(),
                timeout=self.config.connect_timeout,
            )
            if isinstance(message, bytes):
                frame = VolcengineV3Codec.parse_server_frame(message)
                self.require_event(frame, CONNECTION_FINISHED)
        except Exception:
            pass
        await websocket.close()

    @staticmethod
    def require_event(frame: V3Frame, expected_event: int) -> None:
        if frame.event != expected_event:
            raise RuntimeError(
                f"期望TTS事件{expected_event}，实际为{frame.event}"
            )

    @staticmethod
    def require_session(frame: V3Frame, expected_session_id: str) -> None:
        if frame.identifier != expected_session_id:
            raise RuntimeError(
                "TTS响应的session不匹配："
                f"期望{expected_session_id!r}，实际为{frame.identifier!r}"
            )

    @staticmethod
    def raise_for_failure(frame: V3Frame) -> None:
        if frame.message_type == ERROR_RESPONSE:
            message = frame.payload.decode("utf-8", errors="replace")
            raise RuntimeError(f"TTS协议错误{frame.error_code}：{message}")
        if frame.event == CONNECTION_FAILED:
            message = frame.payload.decode("utf-8", errors="replace")
            raise RuntimeError(f"TTS连接失败：{message}")
        if frame.event == SESSION_FAILED:
            message = frame.payload.decode("utf-8", errors="replace")
            raise RuntimeError(f"TTS会话失败：{message}")


class VolcengineTTSSession:
    """One synthesis turn on a persistent ``VolcengineTTSClient``."""

    def __init__(
        self,
        client: VolcengineTTSClient,
        session_id: str,
        user_id: str,
    ) -> None:
        self.client = client
        self.id = session_id
        self.user_id = user_id
        self.started = False
        self.finished = False
        self.finish_sent = False
        self.reader_active = False
        self.terminal_event = asyncio.Event()
        # 上一次收到文本 chunk 的时间；用于判断是否刚从长静默恢复
        self._last_text_at: float | None = None

    async def _send_text_frame(self, text: str) -> None:
        await self.client.send_frame(
            TASK_REQUEST,
            session_id=self.id,
            payload=self.build_request(TASK_REQUEST, text=text),
        )

    async def send_text(self, text: str) -> None:
        '''发送文本做tts'''
        if not text:
            return
        if not self.started or self.finish_sent or self.finished:
            raise RuntimeError("TTS会话当前不接收文本")

        now = time.perf_counter()
        # 本 session 第一次收文本，视为已超过空闲阈值（用户刚说完）
        idle_seconds = (
            now - self._last_text_at
            if self._last_text_at is not None
            else FORCE_PERIOD_IDLE_SECONDS + 1.0
        )
        self._last_text_at = now

        if idle_seconds > FORCE_PERIOD_IDLE_SECONDS:
            # 首包：沿用词边界强插句号，尽快触发首段音频
            forced = insert_force_period_at_word_boundary(text)
            if forced is not None:
                logger.info(
                    "Volcengine TTS force period on first chunk: session_id=%s text=%r",
                    self.id,
                    forced,
                )
                text = forced
        else:
            # 后续包：不额外插入，只把已有标点改成句号便于切句
            text = replace_punctuation_with_period(text)

        await self._send_text_frame(text)

    def build_request(self, event: int, *, text: str | None = None) -> dict[str, Any]:
        req_params: dict[str, Any] = {
            "speaker": self.client.config.speaker,
            "audio_params": {
                "format": TTS_AUDIO_FORMAT,
                "sample_rate": TTS_SAMPLE_RATE,
            },
        }
        if text is not None:
            req_params["text"] = text
        return {
            "user": {"uid": self.user_id},
            "namespace": "BidirectionalTTS",
            "event": event,
            "req_params": req_params,
        }

    async def finish(self) -> None:
        if not self.started or self.finish_sent or self.finished:
            return
        self.finish_sent = True
        await self.client.send_frame(
            FINISH_SESSION,
            session_id=self.id,
            payload={},
        )

    async def audio_chunks(self) -> AsyncIterator[bytes]:
        self.reader_active = True
        try:
            while not self.finished:
                frame = await self.client.receive_frame(
                    self.client.config.response_timeout
                )
                self.client.raise_for_failure(frame)
                self.client.require_session(frame, self.id)
                if frame.event == TTS_RESPONSE and frame.is_audio:
                    if frame.payload:
                        yield frame.payload
                    continue
                if frame.event in (SESSION_FINISHED, SESSION_CANCELED):
                    self.mark_terminal()
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.client.abort_connection()
            raise
        finally:
            self.reader_active = False

    async def cancel(self) -> None:
        if not self.started or self.finished:
            return
        if self.finish_sent:
            await self.client.abort_connection()
            return
        try:
            await self.client.send_frame(
                CANCEL_SESSION,
                session_id=self.id,
                payload={},
            )
            await asyncio.sleep(0)
            if self.reader_active:
                await asyncio.wait_for(
                    self.terminal_event.wait(),
                    timeout=self.client.config.cancel_timeout,
                )
            else:
                async with asyncio.timeout(self.client.config.cancel_timeout):
                    while not self.finished:
                        frame = await self.client.receive_frame(
                            self.client.config.cancel_timeout
                        )
                        self.client.raise_for_failure(frame)
                        self.client.require_session(frame, self.id)
                        if frame.event == SESSION_CANCELED:
                            self.mark_terminal()
        except Exception:
            await self.client.abort_connection()

    def mark_terminal(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.terminal_event.set()
        self.client.release_session(self)

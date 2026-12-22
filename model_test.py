#!/usr/bin/env python3
# minimal call to the model backend_url
import argparse
import asyncio
import base64
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from websockets.asyncio.client import ClientConnection, connect


AUDIO_PATH = Path("assets/hello_zh.wav")
INPUT_SAMPLE_RATE = 16000
PACKET_MS = 20
SILENCE_SECONDS = 1
RESPONSE_TIMEOUT_SECONDS = 60
IDLE_TIMEOUT_SECONDS = 10
CONNECT_TIMEOUT_SECONDS = 10
SYSTEM_PROMPT_PATH = Path("html/default_system_prompt.md")
MAX_OUTPUT_TOKENS = 20
TEMPERATURE = 0.7


def decode_event(message: str | bytes) -> dict:
    if not isinstance(message, str):
        raise RuntimeError("推理服务返回的message不是str")
    payload = json.loads(message)
    if not isinstance(payload, dict):
        raise RuntimeError("推理服务返回的JSON不是对象")
    return payload


def require_event(event: dict, expected_type: str) -> None:
    actual_type = event.get("type")
    if actual_type != expected_type:
        raise RuntimeError(f"期望推理事件{expected_type!r}，实际为{actual_type!r}")


async def recv_event(websocket: ClientConnection, timeout: float) -> dict:
    return decode_event(await asyncio.wait_for(websocket.recv(), timeout=timeout))


def load_pcm16_mono(path: Path, target_sr: int) -> bytes:
    """读 wav，必要时转 mono 并重采样到 target_sr，返回 pcm_s16le。"""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    sample_rate = int(sample_rate)
    if sample_rate != target_sr:
        if sample_rate <= 0:
            raise ValueError(f"invalid sample_rate={sample_rate}")
        target_len = int(round(audio.shape[0] * target_sr / sample_rate))
        if target_len <= 0:
            raise ValueError(
                f"resample produced empty audio: {sample_rate} Hz -> {target_sr} Hz"
            )
        x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    pcm = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


async def send_pcm(websocket: ClientConnection, pcm: bytes) -> None:
    packet_bytes = INPUT_SAMPLE_RATE * PACKET_MS // 1000 * 2
    for offset in range(0, len(pcm), packet_bytes):
        packet = pcm[offset : offset + packet_bytes]
        if len(packet) < packet_bytes:
            packet = packet + bytes(packet_bytes - len(packet))
        await websocket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(packet).decode("ascii"),
                }
            )
        )


async def collect_text(websocket: ClientConnection) -> str:
    parts: list[str] = []
    loop = asyncio.get_running_loop()
    deadline = loop.time() + RESPONSE_TIMEOUT_SECONDS
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(f"{RESPONSE_TIMEOUT_SECONDS}秒内未收完模型输出")
        try:
            event = await recv_event(
                websocket, timeout=min(IDLE_TIMEOUT_SECONDS, remaining)
            )
        except asyncio.TimeoutError:
            break
        event_type = event.get("type")
        if event_type == "error":
            raise RuntimeError(event.get("error"))
        if event_type == "response.output_text.delta":
            delta = str(event.get("delta", ""))
            if delta:
                print(f"[delta] {delta}")
                parts.append(delta)
        elif event_type == "response.output_text.done":
            print(f"[done] {event.get('text', '')}")
        else:
            print(f"[{event_type}]")
    return "".join(parts)


async def call_backend(backend_url: str, audio_path: Path) -> None:
    pcm = load_pcm16_mono(audio_path, INPUT_SAMPLE_RATE)
    packet_bytes = INPUT_SAMPLE_RATE * PACKET_MS // 1000 * 2
    silence = bytes(packet_bytes * (SILENCE_SECONDS * 1000 // PACKET_MS))
    instructions = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    async with connect(
        backend_url,
        open_timeout=CONNECT_TIMEOUT_SECONDS,
        max_size=None,
        ping_interval=None,
    ) as websocket:
        created = await recv_event(websocket, CONNECT_TIMEOUT_SECONDS)
        require_event(created, "session.created")
        print(f"session_id={created['session']['id']}")
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "instructions": instructions,
                        "output_modalities": ["text"],
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "temperature": TEMPERATURE,
                        "audio": {
                            "input": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": INPUT_SAMPLE_RATE,
                                },
                            },
                        },
                    },
                },
                ensure_ascii=False,
            )
        )
        updated = await recv_event(websocket, CONNECT_TIMEOUT_SECONDS)
        if updated.get("type") == "error":
            raise RuntimeError(f"推理服务拒绝session.update：{updated.get('error')!r}")
        require_event(updated, "session.updated")
        print(f"[{updated['type']}]")

        print(f"send audio {audio_path} bytes={len(pcm)}")
        await send_pcm(websocket, pcm)
        print(f"send silence {SILENCE_SECONDS}s")
        await send_pcm(websocket, silence)
        text = await collect_text(websocket)
        print(f"[text] {text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Call the realtime model backend.")
    parser.add_argument(
        "--backend-url",
        default="ws://127.0.0.1:8001/v1/realtime",
        help=f"推理服务 WebSocket",
    )
    parser.add_argument(
        "--audio",
        default=str(AUDIO_PATH),
        help=f"要发送的 wav (default: {AUDIO_PATH})",
    )
    args = parser.parse_args()
    asyncio.run(call_backend(args.backend_url, Path(args.audio)))

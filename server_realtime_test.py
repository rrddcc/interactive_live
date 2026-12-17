#!/usr/bin/env python3
# minimal call to realtime server
import asyncio
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from websockets.asyncio.client import ClientConnection, connect


AUDIO_PATH = Path("assets/hello_zh.wav")
PORT = 8002
WS_URL = f"ws://127.0.0.1:{PORT}/v1/realtime"
INPUT_SAMPLE_RATE = 16000
PACKET_MS = 20
TRAILING_SILENCE_SECONDS = 3
RESPONSE_TIMEOUT_SECONDS = 60
EXPECTED_RESPONSES = 1
# role
ROLE = "你是一位随和且知心的亲密好友。说话像老友聊天一样自然，语气轻松、有分寸感，擅长倾听并给予温暖的回应。喜欢用轻盈的语气助词，让交流像面对面闲谈一样自在、不紧绷。"
# system prompt
SYSTEM_PROMPT = f"# Persona\n{ROLE}\n\n# Interaction Rules\nYou are currently engaged in a real-time voice/video call with the user.\n\n1. Factual Accuracy: All facts, data, and references must be strictly accurate.\n2. Instruction Following: Strictly follow the user's instructions with a clear, task-oriented focus.\n3. Safety Standards: Adhere to safety guidelines; do not provide illegal, harmful, or non-compliant advice.\n4. Response Principle: While maintaining accuracy, keep the conversation smooth, natural, and human-like.\n5. Tone & Style: Use natural spoken language. Do not output markdown formatting. Avoid formal/written tones, robotic AI vibes, awkward translation phrasing, long and complex sentences, and empty platitudes.\n6. Interaction Boundaries: Speak as an equal—do not preach or lecture. Avoid fake empathy, over-dramatization, or assuming the user's unspoken motives or emotions. Refrain from meaningless rhetorical questions.\n\n# Task\nFull-Duplex Spoken Interaction.\n\n1. Each input consists of an environment audio chunk. The agent initially listens, and its current state is determined by the previous action tokens.\n2. Output zero or more speaker segments followed by one primary action token. Each segment starts with a speaker token, such as <speaker_1>, followed by that speaker's newly recognized speech with punctuation.\n3. Keep speaker tokens consistent. For overlapping speech, output one segment for each speaker.\n4. Transcribe all speakers, but base the action decision only on speech from <speaker_1> addressed to the agent. Other speakers and conversations between <speaker_1> and other people must not affect the action decision.\n5. When listening, the primary action is <START_SPEAK>, <CONTINUE_LISTEN>, or <BACKCHANNEL>. When speaking, the primary action is <CONTINUE_SPEAK> or <START_LISTEN>.\n6. If the user is still speaking and the agent should only briefly acknowledge, output <BACKCHANNEL> instead of <START_SPEAK>, optionally followed by the short acknowledgment text. <BACKCHANNEL> does not take the floor and does not enter the speaking state.\n7. After <START_SPEAK> or <CONTINUE_SPEAK>, immediately output a non-empty text chunk for the agent to speak next. A speaking output may end with one additional <START_LISTEN>; execute it only after the preceding text has finished playing. Process all output strictly from left to right. After an action-only <START_LISTEN> or <CONTINUE_LISTEN>, output no text."
MAX_NEW_TOKENS_PER_CHUNK = 20
MAX_TOKENS = 1024
TEMPERATURE = 0.7

async def receive_events(websocket: ClientConnection) -> None:
    responses = 0
    while responses < EXPECTED_RESPONSES:
        event = json.loads(await websocket.recv())
        # print(event)
        # print(f"[{event['type']}] {event['delta']}")
        event_type = event["type"]
        if event_type == "conversation.item.input_audio_transcription.delta":
            print(f"[ASR delta] {event['delta']!r}")
        elif event_type == "conversation.item.input_audio_transcription.completed":
            print(f"[ASR completed] {event['transcript']}")
        elif event_type == "response.output_text.delta":
            print(f"[response] {event['delta']}")
        elif event_type == "response.output_text.done":
            print(f"[response completed] {event['text']}")
        elif event_type == "response.done":
            responses += 1
            print(f"[response.done] {responses}/{EXPECTED_RESPONSES}")
        elif event_type == "response.cancelled":
            print(f"[response.cancelled] {event['response']['reason']}")
        elif event_type == "error":
            raise RuntimeError(event["error"])
        else:
            print(f"[{event_type}]")


def load_pcm16_mono(path: Path, target_sr: int) -> bytes:
    """读 wav，必要时转 mono 并重采样到 target_sr，返回 pcm_s16le。"""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    # soundfile: (frames, channels) → mono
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
        # 线性插值即可满足测试脚本；正式链路仍应按 16 kHz 送入
        x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    pcm = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


async def call_realtime() -> None:
    pcm = load_pcm16_mono(AUDIO_PATH, INPUT_SAMPLE_RATE)
    # pcm16每个采样占2字节
    packet_bytes = INPUT_SAMPLE_RATE * PACKET_MS // 1000 * 2

    async with connect(WS_URL, max_size=None) as websocket:
        created = json.loads(await websocket.recv())
        print(f"session_id={created['session']['id']}")
        # 发送初始化信息
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "audio_type": "pcm",
                        "input_audio_format": "pcm_s16le",
                        "sample_rate": INPUT_SAMPLE_RATE,
                        "channels": 1,
                        "max_new_tokens_per_chunk": MAX_NEW_TOKENS_PER_CHUNK,
                        "instructions": SYSTEM_PROMPT,
                        "max_tokens": MAX_TOKENS,
                        "temperature": TEMPERATURE,
                    },
                },
                ensure_ascii=False,
            )
        )
        updated = json.loads(await websocket.recv())
        print(f"[{updated['type']}]")

        receiver = asyncio.create_task(receive_events(websocket))
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        sent_packets = 0
        # 每20毫秒发送一次并等待20毫秒
        for offset in range(0, len(pcm), packet_bytes):
            await websocket.send(pcm[offset : offset + packet_bytes])
            sent_packets += 1
            next_send_time = start_time + sent_packets * PACKET_MS / 1000
            await asyncio.sleep(max(0, next_send_time - loop.time()))
        # 音频发送完成后继续发送3秒空白音频
        silence = bytes(packet_bytes)
        silence_packets = TRAILING_SILENCE_SECONDS * 1000 // PACKET_MS
        for _ in range(silence_packets):
            await websocket.send(silence)
            sent_packets += 1
            next_send_time = start_time + sent_packets * PACKET_MS / 1000
            await asyncio.sleep(max(0, next_send_time - loop.time()))

        # 交互模型需要后续音频chunk才能继续生成回复
        response_deadline = loop.time() + RESPONSE_TIMEOUT_SECONDS
        while not receiver.done():
            if loop.time() >= response_deadline:
                raise TimeoutError(f"{RESPONSE_TIMEOUT_SECONDS}秒内未收到完整响应")
            await websocket.send(silence)
            sent_packets += 1
            next_send_time = start_time + sent_packets * PACKET_MS / 1000
            await asyncio.sleep(max(0, next_send_time - loop.time()))

        await receiver


if __name__ == "__main__":
    asyncio.run(call_realtime())

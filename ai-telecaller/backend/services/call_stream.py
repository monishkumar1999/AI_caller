"""One reader and one ordered conversation worker per phone call."""
import asyncio
import base64
import contextlib
import json
import logging
import os
import time
import uuid
from collections import deque

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from services import call_service, koyal
from services.call_audio import _audio_bytes_to_ulaw_8k, _pcm16_8k_to_wav_bytes, _ulaw_to_pcm16
from services.telephony import Plivo
from services.voice_service import synthesize_speech, transcribe_audio, voice_for_text

logger = logging.getLogger(__name__)
FRAME = 160  # 20 ms, 8 kHz PCMU
_active: dict[str, asyncio.Event] = {}


def end_stream(call_id: str) -> None:
    if call_id in _active:
        _active[call_id].set()


class SpeechBuffer:
    """Reframe variable-size packets before measuring speech and trailing silence."""

    def __init__(
        self,
        silence_ms: int = 360,
        *,
        min_rms: float = 180.0,
        max_rms: float = 500.0,
        min_voiced_frames: int = 8,
    ):
        self.pending = b""
        self.lead = deque(maxlen=10)  # 200 ms of quiet consonants before onset
        self.end_frames = max(16, min(75, silence_ms // 20))
        self.min_rms = min_rms
        self.max_rms = max_rms
        self.min_voiced_frames = min_voiced_frames
        self.noise = 80.0
        self.reference = np.empty(0, dtype=np.float32)
        self.reference_until = 0.0
        self.frames = []
        self.voiced = self.silent = self.consecutive = 0

    def remember_playback(self, data: bytes):
        """Keep only the most recent 1.5 seconds of outgoing phone audio in this call."""
        now = time.monotonic()
        if now > self.reference_until:
            self.reference = self.reference[:0]
        samples = _ulaw_to_pcm16(data).astype(np.float32)
        self.reference = np.concatenate((self.reference, samples))[-12000:]
        self.reference_until = now + 1.5

    def is_echo(self, pcm: np.ndarray) -> bool:
        """Reject strongly correlated playback even after delay and gain changes."""
        if len(self.reference) < FRAME or time.monotonic() > self.reference_until:
            return False
        frame = pcm.astype(np.float32)
        frame -= frame.mean()
        power = float(frame @ frame)
        if power < FRAME * 80 ** 2:
            return False
        ref = self.reference
        corr = np.correlate(ref, frame, mode="valid")
        energy = np.cumsum(np.r_[0., ref * ref], dtype=np.float64)
        window = energy[FRAME:] - energy[:-FRAME]
        return bool(np.any((window > FRAME * 80 ** 2) & (corr ** 2 > 0.65 ** 2 * window * power)))

    def feed(self, data: bytes):
        data = self.pending + data
        end = len(data) - len(data) % FRAME
        self.pending = data[end:]
        for offset in range(0, end, FRAME):
            pcm = _ulaw_to_pcm16(data[offset:offset + FRAME])
            frame = pcm.astype(np.float32)
            frame -= frame.mean()
            energy = float(np.mean(frame ** 2))
            zcr = float(np.mean(np.diff(np.signbit(frame)))) if len(frame) > 1 else 0.0
            threshold = max(self.min_rms, min(self.max_rms, self.noise * 3.2))
            if energy > threshold ** 2 and self.is_echo(pcm):
                # Preserve timing so a real speaker can still interrupt mid-reply.
                pcm = np.zeros_like(pcm)
                energy = 0.0
            # Reject electrical static/clicks (extreme ZCR) and low-frequency DC hum unless strong speech.
            speech_like = energy > threshold ** 2 and (0.01 <= zcr <= 0.48 or energy > 750 ** 2)
            if speech_like:
                if not self.frames:
                    self.frames.extend(self.lead)
                    self.lead.clear()
                self.voiced += 1
                # Require sustained, louder speech-like audio (200 ms > 950 RMS) before interrupting AI playback.
                self.consecutive = self.consecutive + 1 if (speech_like and energy > 950 ** 2) else 0
                self.silent = 0
                if self.consecutive == 10:
                    yield "speech", None
            else:
                self.consecutive = 0
                if not self.frames:
                    self.noise = 0.95 * self.noise + 0.05 * min(energy ** 0.5, 400.0)
                    self.lead.append(pcm)
                    continue
                self.silent += 1
            self.frames.append(pcm)
            if self.silent >= self.end_frames or len(self.frames) >= 1500:
                # Require sustained foreground speech to avoid triggering STT on background noise.
                if self.voiced >= self.min_voiced_frames:
                    yield "turn", np.concatenate(self.frames)
                self.frames.clear()
                self.voiced = self.silent = self.consecutive = 0


class CallStream:
    def __init__(self, socket: WebSocket, carrier: Plivo, record: dict):
        self.socket = socket
        self.carrier = carrier
        self.record = record
        self.call_id = record["id"]
        self.inbound = self.call_id == call_service.inbound_id(carrier.name, record["call_sid"])
        self.stream = ""
        self.audio = SpeechBuffer(
            int(os.getenv("CALL_END_SILENCE_MS", "900")),
            min_rms=float(os.getenv("VAD_MIN_RMS", "380")),
            max_rms=float(os.getenv("VAD_MAX_RMS", "1200")),
            min_voiced_frames=int(os.getenv("VAD_MIN_VOICED_FRAMES", "14")),
        )
        self.turns = asyncio.Queue(maxsize=4)
        self.playback = None
        self.checkpoint = None
        self.drained = asyncio.Event()
        self.generation = 0
        self.done = asyncio.Event()

    async def audio_chunks(self, text: str, greeting: bool):
        data = None
        if greeting:
            if self.inbound:
                data = await call_service.default_greeting(True)
            else:
                data = call_service.take_outbound_greeting(self.call_id)
        if data is None:
            # Regular replies, or an outbound stream after a backend restart.
            voice = voice_for_text(text, self.record.get("voice") or None)
            if voice.startswith("koyal:"):
                if not greeting:
                    asyncio.create_task(call_service.add_call_usage(self.call_id, koyal_chars=len(text)))
                async with contextlib.aclosing(koyal.stream(text, voice, phone=True)) as stream:
                    async for chunk in stream:
                        yield chunk
                return
            audio, _ = await asyncio.wait_for(synthesize_speech(text, self.record.get("voice") or None, phone=True), 15)
            data = await asyncio.to_thread(_audio_bytes_to_ulaw_8k, audio, normalize=True)
        if not data:
            raise ValueError("Empty TTS audio")
        for i in range(0, len(data), FRAME * 5):
            yield data[i:i + FRAME * 5]

    async def play(self, text: str, *, greeting: bool = False):
        loop = asyncio.get_running_loop()
        started = loop.time()
        self.drained.clear()
        # A small lead absorbs network jitter. Let the carrier clock playback.
        sent = 0
        async with contextlib.aclosing(self.audio_chunks(text, greeting)) as chunks:
            async for chunk in chunks:
                if not sent:
                    start = loop.time()
                    self.checkpoint = uuid.uuid4().hex
                else:
                    await asyncio.sleep(max(0, start + sent / 8000 - 0.2 - loop.time()))
                payload = base64.b64encode(chunk).decode("ascii")
                self.audio.remember_playback(chunk)
                await self.socket.send_json(self.carrier.play(self.stream, payload))
                if greeting and not sent:
                    logger.info("Call %s greeting first packet in %.1f ms", self.call_id, (loop.time() - started) * 1000)
                sent += len(chunk)
        await self.socket.send_json(self.carrier.checkpoint(self.stream, self.checkpoint))
        try:
            await asyncio.wait_for(self.drained.wait(), 4)
        except TimeoutError:
            logger.warning("Playback acknowledgement timed out for %s", self.call_id)
        finally:
            self.checkpoint = None

    async def interrupt(self):
        if not (self.playback and not self.playback.done()):
            return
        self.generation += 1
        queued = self.checkpoint is not None
        self.playback.cancel()
        logger.info("Interrupted playback for %s (queued=%s)", self.call_id, queued)
        if queued:
            await self.socket.send_json(self.carrier.clear(self.stream))
        self.checkpoint = None

    async def speak(self, text: str, generation: int, *, greeting: bool = False):
        if generation != self.generation:
            return  # New speech arrived during inference.
        self.playback = asyncio.create_task(self.play(text, greeting=greeting))
        try:
            await self.playback
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
        finally:
            self.playback = None

    async def converse(self):
        # Start playback immediately. Complete history initialization before the
        # first caller turn, even if the greeting is interrupted.
        async with asyncio.TaskGroup() as opening:
            opening.create_task(call_service.start_conversation(self.call_id, self.record, self.inbound))
            await self.speak(call_service.greeting_text(self.record, self.inbound), 0, greeting=True)
        retries = unclear = 0
        while True:
            try:
                generation, pcm = await asyncio.wait_for(self.turns.get(), 15 if retries else 12)
            except TimeoutError:
                if not retries and not self.audio.frames:
                    await self.speak(call_service.silence_text(self.record, retries), self.generation)
                    retries += 1
                continue
            goodbye = False
            try:
                t0 = asyncio.get_running_loop().time()
                text, source = await asyncio.wait_for(
                    transcribe_audio(
                        _pcm16_8k_to_wav_bytes(pcm),
                        "call.wav",
                        language=call_service.call_language(self.record),
                        phone=True,
                        stt_provider=self.record.get("stt_provider") or None,
                    ),
                    20,
                )
                stt_ms = (asyncio.get_running_loop().time() - t0) * 1000
                if source == "silence" or not text.strip():
                    continue
                if source == "sarvam":
                    asyncio.create_task(
                        call_service.add_call_usage(self.call_id, sarvam_seconds=len(pcm) / 8000.0)
                    )
                retries = 0
                t_llm = asyncio.get_running_loop().time()
                if call_service.unclear_turn(text, self.record):
                    unclear += 1
                    reply = await call_service.ask_again(self.call_id, self.record, unclear)
                else:
                    unclear = 0
                    reply = await call_service.conversation_turn(self.call_id, self.record, text.strip())
                    goodbye = call_service.is_goodbye(text)
                llm_ms = (asyncio.get_running_loop().time() - t_llm) * 1000
                logger.info("Call %s turn latency: stt=%.0fms (%s), llm=%.0fms", self.call_id, stt_ms, source, llm_ms)
            except Exception as exc:
                logger.warning("Call %s turn failed (%s)", self.call_id, type(exc).__name__)
                reply = call_service.repeat_text(self.record)
            await self.speak(reply, generation)
            if goodbye and generation == self.generation:
                with contextlib.suppress(Exception):
                    await self.carrier.hangup(self.record.get("call_sid", ""))
                return

    async def receive(self, timeout: float) -> dict:
        raw = await asyncio.wait_for(self.socket.receive_text(), timeout)
        if len(raw) > 65536:
            raise ValueError("Oversized frame")
        msg = json.loads(raw)
        if not isinstance(msg, dict) or not isinstance(msg.get("event"), str):
            raise ValueError("Invalid event")
        return msg

    async def start(self):
        msg = await self.receive(10)
        if msg["event"] == "connected":
            msg = await self.receive(10)
        if msg["event"] != "start":
            raise ValueError("Expected start")
        info = msg["start"]
        fmt = info["mediaFormat"]
        if (self.carrier.start_call(info) != self.record["call_sid"]
                or fmt["encoding"] != "audio/x-mulaw" or int(fmt["sampleRate"]) != 8000
                or int(fmt.get("channels", 1)) != 1):
            raise ValueError("Incompatible stream")
        self.stream = info[self.carrier.stream_key]
        if not isinstance(self.stream, str) or not self.stream:
            raise ValueError("Missing stream ID")

    async def listen(self):
        while True:
            msg = await self.receive(45)
            event = msg["event"]
            if msg.get(self.carrier.stream_key, self.stream) != self.stream:
                raise ValueError("Unexpected stream ID")
            if event == "stop":
                return
            if event in ("error", "start"):
                raise ValueError("Stream error")
            if event == "media":
                media = msg["media"]
                if media.get("track", "inbound") != "inbound":
                    continue
                for kind, pcm in self.audio.feed(base64.b64decode(media["payload"], validate=True)):
                    if kind == "speech":
                        await self.interrupt()
                    else:
                        if self.turns.full():
                            with contextlib.suppress(asyncio.QueueEmpty):
                                self.turns.get_nowait()
                        self.turns.put_nowait((self.generation, pcm))
            elif self.checkpoint and self.carrier.played(msg) == self.checkpoint:
                logger.info("Playback acknowledged for %s", self.call_id)
                self.drained.set()
            elif event == "clearedAudio":
                logger.debug("Carrier cleared playback for %s", self.call_id)
            # DTMF and future non-media notifications do not carry speech.


async def handle_stream(socket: WebSocket, carrier: Plivo, record: dict):
    session = CallStream(socket, carrier, record)
    call_id = session.call_id
    if call_id in _active or record["status"] in call_service.FINAL_STATUSES:
        await socket.close(code=1008)
        return
    _active[call_id] = session.done
    tasks = []
    status = "completed"
    try:
        await socket.accept()
        await session.start()
        logger.info("%s audio connected for %s", carrier.name, call_id)
        tasks = [asyncio.create_task(coro) for coro in (
            session.listen(), session.converse(), session.done.wait(),
        )]
        finished, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in finished:
            task.result()
    except WebSocketDisconnect as exc:
        if exc.code not in (1000, 1001):
            status = "failed"
    except Exception as exc:
        logger.warning("%s stream %s failed (%s)", carrier.name, call_id, type(exc).__name__)
        status = "failed"
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        _active.pop(call_id, None)
        call_service._CALL_HISTORIES.pop(call_id, None)
        with contextlib.suppress(RuntimeError, WebSocketDisconnect, OSError):
            await socket.close(code=1000 if status == "completed" else 1011)
        await call_service.update_phone_call_status(call_id=call_id, status=status)

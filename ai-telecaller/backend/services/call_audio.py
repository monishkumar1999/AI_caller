import io
import wave

import av
import numpy as np


def _ulaw_to_pcm16(ulaw_bytes: bytes) -> np.ndarray:
    """Decode 8-bit G.711 mu-law bytes to signed 16-bit PCM numpy array."""
    u = ~np.frombuffer(ulaw_bytes, dtype=np.uint8)
    sign = (u & 0x80).astype(np.int32)
    exponent = ((u >> 4) & 0x07).astype(np.int32)
    mantissa = (u & 0x0F).astype(np.int32)
    sample = ((mantissa << 3) + 0x84) << exponent
    sample -= 0x84
    pcm = np.where(sign != 0, -sample, sample)
    return np.clip(pcm, -32768, 32767).astype(np.int16)


def _pcm16_to_ulaw(pcm: np.ndarray) -> bytes:
    """Encode signed 16-bit PCM numpy array to 8-bit G.711 mu-law bytes."""
    samples = pcm.astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0x00)
    mag = np.minimum(np.abs(samples), 32635) + 0x84
    exponent = np.zeros_like(mag)
    for exp in range(7, 0, -1):
        mask = mag >= (0x80 << exp)
        exponent = np.where((exponent == 0) & mask, exp, exponent)
    mantissa = (mag >> (exponent + 3)) & 0x0F
    ulaw = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def _pcm16_8k_to_wav_bytes(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _audio_bytes_to_ulaw_8k(audio_bytes: bytes, *, normalize: bool = False) -> bytes:
    """Decode TTS audio (MP3/WAV) and resample to 8kHz mono mu-law for phone playback."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=8000)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(audio_bytes)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return b""
    pcm = np.concatenate(chunks)
    if not normalize:
        return _pcm16_to_ulaw(pcm)
    pcm = pcm.astype(np.float32)
    peak = float(np.max(np.abs(pcm)))
    # Normalize speech level for 8-bit mu-law telephony clarity without clipping.
    if peak > 200:
        pcm = np.clip(pcm * (27500.0 / peak), -32768.0, 32767.0)
    return _pcm16_to_ulaw(pcm.astype(np.int16))


def greeting_audio(audio_bytes: bytes) -> bytes:
    return trim_greeting(_audio_bytes_to_ulaw_8k(audio_bytes, normalize=True))


def trim_greeting(data: bytes) -> bytes:
    """Keep 40 ms before the first audible sample to protect soft consonants."""
    samples = _ulaw_to_pcm16(data)
    audible = np.flatnonzero(np.abs(samples) > 250)
    if not audible.size:
        raise ValueError("Silent greeting")
    return data[max(0, int(audible[0]) - 320):]

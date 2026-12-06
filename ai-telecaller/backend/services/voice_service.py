import asyncio
import io
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np
from openai import AsyncOpenAI

VOICE_OPTIONS: list[dict[str, str]] = [
    {"id": "en-IN-NeerjaNeural", "label": "Indian English · Neerja (Female)"},
    {"id": "en-IN-PrabhatNeural", "label": "Indian English · Prabhat (Male)"},
    {"id": "ta-IN-PallaviNeural", "label": "Tamil · Pallavi (Female)"},
    {"id": "ta-IN-ValluvarNeural", "label": "Tamil · Valluvar (Male)"},
    {"id": "piper:ta_IN-google-medium", "label": "Tamil · Piper (Open-Source)"},
    {"id": "piper:en_US-lessac-medium", "label": "US English · Piper (Open-Source)"},
]

_whisper_model: Any = None
_piper_voices: dict[str, Any] = {}


def get_whisper_model():
    """Lazily load the open-source faster-whisper STT model on CPU."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        model_name = os.getenv("STT_MODEL", "base.en").strip() or "base.en"
        _whisper_model = WhisperModel(model_name, device="cpu", compute_type="int8")
    return _whisper_model


def get_piper_voice(voice_name: str):
    """Lazily download and load an open-source Piper TTS voice."""
    if voice_name not in _piper_voices:
        from piper import PiperVoice
        from piper.download_voices import download_voice

        voice_dir = Path(os.getenv("PIPER_MODEL_DIR", "/tmp/piper_voices"))
        voice_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = voice_dir / f"{voice_name}.onnx"
        if not onnx_path.exists():
            download_voice(voice_name, voice_dir)
        _piper_voices[voice_name] = PiperVoice.load(onnx_path)
    return _piper_voices[voice_name]


def decode_audio_to_16k_mono(audio_path: str) -> np.ndarray:
    """Decode any browser audio format (.webm, .wav, .ogg) to 16kHz mono float32."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(audio_path) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _transcribe_local_file(audio_path: str) -> str:
    model = get_whisper_model()
    audio = decode_audio_to_16k_mono(audio_path)
    if audio.size == 0:
        return ""
    prompt = os.getenv("STT_PROMPT", "").strip() or None
    lang = os.getenv("STT_LANGUAGE", "en").strip()
    transcribe_kwargs: dict[str, Any] = {"vad_filter": True, "initial_prompt": prompt}
    if lang and lang.lower() != "auto":
        transcribe_kwargs["language"] = lang
    segments, _ = model.transcribe(audio, **transcribe_kwargs)
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


async def _transcribe_with_groq(audio_bytes: bytes, filename: str) -> str:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    client = AsyncOpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
    stt_model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip() or "whisper-large-v3-turbo"
    prompt = os.getenv("STT_PROMPT", "").strip() or None
    lang = os.getenv("STT_LANGUAGE", "en").strip()
    kwargs: dict[str, Any] = {"model": stt_model, "file": (filename, audio_bytes, "audio/webm")}
    if lang and lang.lower() != "auto":
        kwargs["language"] = lang
    if prompt:
        kwargs["prompt"] = prompt
    result = await client.audio.transcriptions.create(**kwargs)
    return (result.text or "").strip()


async def transcribe_audio(audio_bytes: bytes, filename: str) -> tuple[str, str]:
    """Transcribe audio using Groq whisper-large-v3-turbo or local faster-whisper."""
    stt_provider = os.getenv("STT_PROVIDER", "auto").strip().lower()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if stt_provider == "groq" or (stt_provider == "auto" and groq_key):
        try:
            text = await _transcribe_with_groq(audio_bytes, filename)
            return text, "groq"
        except Exception as exc:
            if stt_provider == "groq":
                raise
            print(f"[STT] Groq failed, falling back to local faster-whisper: {exc}", flush=True)

    suffix = Path(filename).suffix or ".webm"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        text = await asyncio.to_thread(_transcribe_local_file, str(tmp_path))
        return text, "local"
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _synthesize_piper_wav(text: str, voice_name: str) -> bytes:
    voice = get_piper_voice(voice_name)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue()


async def _synthesize_edge_mp3(text: str, voice_name: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice_name)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


async def synthesize_speech(text: str, requested_voice: str | None = None) -> tuple[bytes, str]:
    """Synthesize speech audio bytes and return (audio_bytes, media_type)."""
    voice = (requested_voice or os.getenv("TTS_VOICE", "en-IN-NeerjaNeural")).strip()
    if voice.startswith("piper:") or "Neural" not in voice:
        piper_name = voice.removeprefix("piper:")
        wav_bytes = await asyncio.to_thread(_synthesize_piper_wav, text, piper_name)
        return wav_bytes, "audio/wav"

    mp3_bytes = await _synthesize_edge_mp3(text, voice)
    return mp3_bytes, "audio/mpeg"

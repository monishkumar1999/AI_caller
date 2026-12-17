import asyncio
import io
import logging
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np
from openai import AsyncOpenAI

from services import indic_tamil, koyal, sarvam_service

logger = logging.getLogger(__name__)

_KOYAL_LANGUAGES = {
    "ta": "Tamil", "en-IN": "Indian English", "hi": "Hindi", "te": "Telugu",
    "kn": "Kannada", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati",
}
VOICE_OPTIONS: list[dict[str, str]] = [
    *[{"id": key, "label": f"Sarvam Bulbul v3 · {name} ({gender})"}
      for key, name, gender in sarvam_service.SARVAM_VOICES],
    *[{"id": v.key, "label": f"Plivo Koyal · {_KOYAL_LANGUAGES[v.language]} · {v.name} ({v.gender})"}
      for v in koyal.VOICES.values()],
    {"id": "ta-IN-PallaviNeural", "label": "Tamil · Pallavi (Female)"},
    {"id": "ta-IN-ValluvarNeural", "label": "Tamil · Valluvar (Male)"},
    {"id": "en-IN-NeerjaNeural", "label": "Indian English · Neerja (Female)"},
    {"id": "en-IN-NeerjaExpressiveNeural", "label": "Indian English · Neerja Expressive (Female)"},
    {"id": "en-IN-PrabhatNeural", "label": "Indian English · Prabhat (Male)"},
    {"id": "hi-IN-SwaraNeural", "label": "Hindi · Swara (Female)"},
    {"id": "hi-IN-MadhurNeural", "label": "Hindi · Madhur (Male)"},
    {"id": "te-IN-ShrutiNeural", "label": "Telugu · Shruti (Female)"},
    {"id": "te-IN-MohanNeural", "label": "Telugu · Mohan (Male)"},
    {"id": "kn-IN-SapnaNeural", "label": "Kannada · Sapna (Female)"},
    {"id": "kn-IN-GaganNeural", "label": "Kannada · Gagan (Male)"},
    {"id": "ml-IN-SobhanaNeural", "label": "Malayalam · Sobhana (Female)"},
    {"id": "ml-IN-MidhunNeural", "label": "Malayalam · Midhun (Male)"},
    {"id": "piper:ta_IN-google-medium", "label": "Tamil · Piper (Open-Source)"},
    {"id": "piper:en_US-lessac-medium", "label": "US English · Piper (Open-Source)"},
]

STT_OPTIONS: list[dict[str, str]] = [
    {"id": "auto", "label": "Auto (Sarvam → Groq → Local)"},
    {"id": "sarvam", "label": "Sarvam AI · Saaras v4 (Best Tamil / Tanglish)"},
    {"id": "plivo", "label": "Plivo · Carrier Speech / Mayna (<GetInput>)"},
    {"id": "groq", "label": "Groq · Whisper Large v3"},
    {"id": "indicconformer", "label": "IndicConformer · Local Tamil (Offline)"},
    {"id": "local", "label": "Faster-Whisper · Local CPU (Offline)"},
]


def default_stt_provider() -> str:
    env_choice = os.getenv("CALL_TAMIL_STT_PROVIDER", "").strip().lower()
    if env_choice in {"auto", "sarvam", "groq", "indicconformer", "local"}:
        return env_choice
    return "sarvam" if sarvam_service.is_configured() else os.getenv("STT_PROVIDER", "auto").strip().lower() or "auto"


_whisper_model: Any = None
_piper_voices: dict[str, Any] = {}


def get_whisper_model():
    """Lazily load the open-source faster-whisper STT model on CPU."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        model_name = os.getenv("STT_MODEL", "base").strip() or "base"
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


def decode_audio_to_16k_mono(audio_path: str | io.BytesIO) -> np.ndarray:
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


def _call_has_speech(wav: bytes) -> bool:
    """Check buffered phone audio with the Silero model bundled in faster-whisper."""
    from faster_whisper.vad import get_speech_timestamps

    with wave.open(io.BytesIO(wav), "rb") as source:
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    if not samples.size:
        return False
    # Interpolate 8 kHz phone samples to 16 kHz for detection only.
    audio = samples.astype(np.float32) / 32768.0
    up = np.repeat(audio, 2)
    up[1:-1:2] = (audio[:-1] + audio[1:]) * 0.5
    return bool(get_speech_timestamps(up, threshold=0.55, min_speech_duration_ms=140))


def _uncertain(segments) -> bool:
    """Reject suspect turns as a whole so missing words cannot change an intent."""
    for segment in segments:
        if not (segment.text or "").strip():
            continue
        if (segment.avg_logprob < -1.0 or segment.compression_ratio > 2.4
                or (segment.no_speech_prob > 0.65 and segment.avg_logprob < -0.55)):
            return True
    return False


def _recognition_settings(language: str | None, phone: bool):
    configured = os.getenv("STT_LANGUAGE", "auto").strip().lower()
    lang = language if configured in ("", "auto") else configured
    prompt = os.getenv("STT_PROMPT", "").strip()
    return lang, prompt or None


def _transcribe_local_file(audio_path: str, language: str | None = None, phone: bool = False) -> str:
    model = get_whisper_model()
    audio = decode_audio_to_16k_mono(audio_path)
    if audio.size == 0:
        return ""
    lang, prompt = _recognition_settings(language, phone)
    transcribe_kwargs: dict[str, Any] = {"vad_filter": not phone, "initial_prompt": prompt}
    if lang and lang.lower() != "auto":
        transcribe_kwargs["language"] = lang
    segments, _ = model.transcribe(audio, **transcribe_kwargs)
    if phone:
        segments = list(segments)
        if _uncertain(segments):
            return ""
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


async def _transcribe_with_groq(audio_bytes: bytes, filename: str, language: str | None = None,
                                phone: bool = False) -> str:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    stt_model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip() or "whisper-large-v3-turbo"
    lang, prompt = _recognition_settings(language, phone)
    if phone and lang == "ta":
        stt_model = os.getenv("CALL_TAMIL_STT_MODEL", "whisper-large-v3").strip() or stt_model
    mime = "audio/wav" if filename.lower().endswith(".wav") else "audio/webm"
    kwargs: dict[str, Any] = {"model": stt_model, "file": (filename, audio_bytes, mime)}
    if lang and lang.lower() != "auto":
        kwargs["language"] = lang
    if prompt:
        kwargs["prompt"] = prompt
    if phone:
        kwargs.update(response_format="verbose_json", temperature=0)
    async with AsyncOpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1") as client:
        result = await client.audio.transcriptions.create(**kwargs)
    if phone and _uncertain(result.segments or []):
        logger.info("Low-confidence phone transcription; requesting clarification")
        return ""
    return (result.text or "").strip()


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    language: str | None = None,
    *,
    phone: bool = False,
    stt_provider: str | None = None,
) -> tuple[str, str]:
    """Transcribe browser audio or a buffered 8 kHz mono phone WAV using the selected STT provider."""
    if phone:
        try:
            if not await asyncio.to_thread(_call_has_speech, audio_bytes):
                return "", "silence"
        except Exception as exc:
            logger.error("Phone speech detector failed (%s)", type(exc).__name__)
            raise

    chosen = (stt_provider or "").strip().lower()
    if not chosen:
        chosen = default_stt_provider() if phone else (os.getenv("STT_PROVIDER", "auto").strip().lower() or "auto")

    if chosen == "indicconformer":
        samples = await asyncio.to_thread(decode_audio_to_16k_mono, io.BytesIO(audio_bytes))
        text = await asyncio.to_thread(indic_tamil.transcribe, samples)
        return (text, "indicconformer") if text else ("", "silence")

    if chosen == "sarvam" or (chosen == "auto" and sarvam_service.is_configured()):
        try:
            text, _ = await sarvam_service.transcribe(audio_bytes, filename, language=language)
            return text, "sarvam"
        except Exception as exc:
            if chosen == "sarvam":
                logger.warning("Sarvam STT failed (%s), falling back to Groq/Local", type(exc).__name__)
            else:
                logger.warning("Auto Sarvam STT failed (%s), falling back", type(exc).__name__)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if chosen == "groq" or (chosen in {"auto", "sarvam"} and groq_key):
        try:
            text = await _transcribe_with_groq(audio_bytes, filename, language=language, phone=phone)
            return text, "groq"
        except Exception as exc:
            if chosen == "groq":
                raise
            logger.warning("Groq STT failed (%s), using local recognition", type(exc).__name__)

    suffix = Path(filename).suffix or ".webm"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        text = await asyncio.to_thread(_transcribe_local_file, str(tmp_path), language, phone)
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

    rate = os.getenv("TTS_RATE", "-4%").strip() or "+0%"
    communicate = edge_tts.Communicate(text, voice_name, rate=rate)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


_MALE_VOICES = {
    "ta-IN-ValluvarNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural",
    "te-IN-MohanNeural", "kn-IN-GaganNeural", "ml-IN-MidhunNeural",
}

# Unicode script ranges -> (female_voice, male_voice) for automatic ChatGPT/Gemini-style voice switching.
_SCRIPT_VOICES: tuple[tuple[int, int, str, str], ...] = (
    (0x0B80, 0x0BFF, "ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"),
    (0x0900, 0x097F, "hi-IN-SwaraNeural", "hi-IN-MadhurNeural"),
    (0x0C00, 0x0C7F, "te-IN-ShrutiNeural", "te-IN-MohanNeural"),
    (0x0C80, 0x0CFF, "kn-IN-SapnaNeural", "kn-IN-GaganNeural"),
    (0x0D00, 0x0D7F, "ml-IN-SobhanaNeural", "ml-IN-MidhunNeural"),
    (0x0980, 0x09FF, "bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"),
    (0x0A80, 0x0AFF, "gu-IN-DhwaniNeural", "gu-IN-NiranjanNeural"),
    (0x0600, 0x06FF, "ar-AE-FatimaNeural", "ar-AE-HamdanNeural"),
)


def voice_for_text(text: str, preferred_voice: str | None = None) -> str:
    """Match the response script while keeping the selected synthesis provider."""
    base = (preferred_voice or os.getenv("TTS_VOICE", "ta-IN-PallaviNeural")).strip()
    if base.startswith("sarvam:"):
        return base
    is_koyal = base.startswith("koyal:")
    if not is_koyal and (base.startswith("piper:") or "Neural" not in base):
        return base
    male = base in _MALE_VOICES
    counts: dict[tuple[str, str], int] = {}
    for ch in text:
        cp = ord(ch)
        for lo, hi, fem, mal in _SCRIPT_VOICES:
            if lo <= cp <= hi:
                pair = (fem, mal)
                counts[pair] = counts.get(pair, 0) + 1
                break
    if counts:
        fem, mal = max(counts, key=counts.get)
        if is_koyal:
            return koyal.select_voice(base, fem.split("-")[0])
        chosen = mal if male else fem
        # Keep preferred voice if it already belongs to the detected script.
        return base if base in (fem, mal) else chosen
    # Pure Latin text: use an English voice so English replies sound natural.
    if is_koyal:
        # Numbers alone should be read in the call's language.
        return koyal.select_voice(base, "en-IN" if any(c.isalpha() for c in text) else "")
    if base.startswith("en-"):
        return base
    return "en-IN-PrabhatNeural" if male else "en-IN-NeerjaNeural"


async def synthesize_speech(text: str, requested_voice: str | None = None, *, phone: bool = False) -> tuple[bytes, str]:
    """Synthesize speech audio bytes and return (audio_bytes, media_type)."""
    voice = voice_for_text(text, requested_voice)
    if voice.startswith("sarvam:"):
        return await sarvam_service.synthesize(text, voice, phone=phone), "audio/wav"
    if voice.startswith("koyal:"):
        return await koyal.synthesize(text, voice, phone=False), "audio/mpeg"
    if voice.startswith("piper:") or "Neural" not in voice:
        piper_name = voice.removeprefix("piper:")
        wav_bytes = await asyncio.to_thread(_synthesize_piper_wav, text, piper_name)
        return wav_bytes, "audio/wav"

    mp3_bytes = await _synthesize_edge_mp3(text, voice)
    return mp3_bytes, "audio/mpeg"

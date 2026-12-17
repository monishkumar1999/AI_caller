"""Sarvam AI Speech-to-Text and Text-to-Speech REST client for Tamil, Tanglish, and Indian languages."""
import base64
import os

import httpx

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

SARVAM_VOICES: tuple[tuple[str, str, str], ...] = (
    ("sarvam:priya", "Priya", "Female"),
    ("sarvam:kavitha", "Kavitha", "Female"),
    ("sarvam:shruti", "Shruti", "Female"),
    ("sarvam:shubh", "Shubh", "Male"),
    ("sarvam:aditya", "Aditya", "Male"),
    ("sarvam:anand", "Anand", "Male"),
)
_VALID_SPEAKERS = {key.split(":", 1)[1] for key, _, _ in SARVAM_VOICES}

_SARVAM_LOCALES: dict[str, str] = {
    "ta": "ta-IN",
    "hi": "hi-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "bn": "bn-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
    "or": "od-IN",
    "en": "en-IN",
}


class SarvamError(RuntimeError):
    """Safe error raised when Sarvam STT fails without exposing secrets or audio."""


_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=12)
    return _client


def api_key() -> str:
    return (os.getenv("SARVAM_API_KEY", "").strip() or os.getenv("SARVAM", "").strip())


def is_configured() -> bool:
    return bool(api_key())


def language_code(language: str | None = None) -> str:
    """Map ISO-639-1 or locale code to Sarvam BCP-47 language_code."""
    clean = (language or "").strip().lower()
    if not clean or clean == "auto":
        return "unknown"
    if "-" in clean:
        prefix, region = clean.split("-", 1)
        return f"{prefix}-{region.upper()}"
    return _SARVAM_LOCALES.get(clean, "unknown")


async def transcribe(
    audio_bytes: bytes, filename: str = "call.wav", language: str | None = None
) -> tuple[str, str]:
    """Transcribe audio via Sarvam Saaras v4 REST API and return (transcript, language_code)."""
    key = api_key()
    if not key:
        raise SarvamError("Sarvam STT requires SARVAM_API_KEY or SARVAM in .env.")
    model = os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip() or "saaras:v4"
    mode = os.getenv("SARVAM_STT_MODE", "codemix").strip() or "codemix"
    lang = language_code(language)
    mime = "audio/wav" if filename.lower().endswith(".wav") else "audio/webm"

    try:
        client = _get_client()
        response = await client.post(
            SARVAM_STT_URL,
            headers={"api-subscription-key": key},
            files={"file": (filename, audio_bytes, mime)},
            data={"model": model, "mode": mode, "language_code": lang},
        )
    except httpx.HTTPError:
        raise SarvamError("Could not reach Sarvam STT API.") from None

    if response.status_code != 200:
        raise SarvamError(f"Sarvam STT failed (HTTP {response.status_code}).")

    try:
        payload = response.json()
    except ValueError:
        raise SarvamError("Sarvam STT returned invalid JSON.") from None

    transcript = (payload.get("transcript") or "").strip()
    detected = (payload.get("language_code") or lang).strip()
    return transcript, detected


_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0B80, 0x0BFF, "ta-IN"),
    (0x0900, 0x097F, "hi-IN"),
    (0x0C00, 0x0C7F, "te-IN"),
    (0x0C80, 0x0CFF, "kn-IN"),
    (0x0D00, 0x0D7F, "ml-IN"),
    (0x0980, 0x09FF, "bn-IN"),
    (0x0A80, 0x0AFF, "gu-IN"),
)


def infer_tts_language(text: str, default: str = "ta-IN") -> str:
    """Detect the dominant Indian script or fall back to en-IN for pure Latin text."""
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for lo, hi, code in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[code] = counts.get(code, 0) + 1
                break
    if counts:
        return max(counts, key=counts.get)  # type: ignore[arg-type]
    if any(ch.isalpha() for ch in text):
        return "en-IN"
    return default


async def synthesize(
    text: str,
    voice: str = "sarvam:priya",
    *,
    phone: bool = False,
    language: str | None = None,
) -> bytes:
    """Synthesize speech via Sarvam Bulbul TTS REST API and return WAV audio bytes."""
    key = api_key()
    if not key:
        raise SarvamError("Sarvam TTS requires SARVAM_API_KEY or SARVAM in .env.")
    speaker = voice.removeprefix("sarvam:").strip().lower() or "priya"
    if speaker not in _VALID_SPEAKERS:
        speaker = "priya"
    model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3").strip() or "bulbul:v3"
    target_lang = language_code(language) if language else infer_tts_language(text)
    if target_lang == "unknown":
        target_lang = "ta-IN"

    payload = {
        "text": text[:2500],
        "target_language_code": target_lang,
        "model": model,
        "speaker": speaker,
        "speech_sample_rate": 8000 if phone else 22050,
    }
    try:
        client = _get_client()
        response = await client.post(
            SARVAM_TTS_URL,
            headers={"api-subscription-key": key, "Content-Type": "application/json"},
            json=payload,
        )
    except httpx.HTTPError:
        raise SarvamError("Could not reach Sarvam TTS API.") from None

    if response.status_code != 200:
        raise SarvamError(f"Sarvam TTS failed (HTTP {response.status_code}).")

    try:
        data = response.json()
        audios = data.get("audios") or []
        if not audios or not isinstance(audios[0], str):
            raise ValueError("Missing audios payload")
        return base64.b64decode(audios[0])
    except Exception:
        raise SarvamError("Sarvam TTS returned invalid audio payload.") from None

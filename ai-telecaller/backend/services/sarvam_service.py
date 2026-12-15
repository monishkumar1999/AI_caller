"""Sarvam AI Speech-to-Text REST client for Tamil, Tanglish, and Indian languages."""
import os

import httpx

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"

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

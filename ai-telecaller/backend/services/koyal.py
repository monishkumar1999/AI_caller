"""Plivo Koyal HTTP speech synthesis for phone playback and web audio."""
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class Voice:
    language: str
    name: str
    gender: str
    voice_id: str

    @property
    def key(self) -> str:
        return f"koyal:{self.language.split('-')[0]}-{self.name.lower()}"


# Public voices from https://www.plivo.com/docs/models/text-to-speech/concepts/voices
VOICES = {v.key: v for v in (
    Voice("ta", "Nandhini", "Female", "wDPugzmr5HSlFv9MaXk0"),
    Voice("ta", "Kathir", "Male", "4YwYWODqig98puWmLYRz"),
    Voice("en-IN", "Nisha", "Female", "H25SvwivznBqsIx1R7hX"),
    Voice("en-IN", "Aarav", "Male", "vGOW5Fzss7kzS9IxCObo"),
    Voice("hi", "Meera", "Female", "6uWzc4xFj31t4jNJUaED"),
    Voice("hi", "Aman", "Male", "OmziUEKO4d83QuGMo3bP"),
    Voice("te", "Abhiram", "Male", "v2jq1LG20JPbAVrlTWmZ"),
    Voice("kn", "Bhavana", "Female", "iNhbJlZPe4LFctxRtJPD"),
    Voice("kn", "Pradeep", "Male", "JlZpUKXSnAs3C1qmfJR8"),
    Voice("bn", "Debasmita", "Female", "cZncSKHriH32h4IKwAF1"),
    Voice("gu", "Hiren", "Male", "xHCIssLpg7mFHuxJAl5D"),
    Voice("mr", "Sanika", "Female", "KCWPtNGDMOQ5bI9SiaIm"),
)}

PHONE = {"container": "raw", "encoding": "pcm_mulaw", "sample_rate": 8000}
MP3 = {"container": "mp3", "encoding": "mp3", "sample_rate": 24000}


class KoyalError(RuntimeError):
    """Safe to return to the UI without including credentials or customer text."""


_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=12)
    return _client


def select_voice(key: str, language: str) -> str:
    preferred = VOICES.get(key)
    if not preferred:
        raise KoyalError("Unknown Koyal voice.")
    if language == "hi" and preferred.language == "mr":
        return key  # Marathi also uses Devanagari.
    matches = [v for v in VOICES.values() if v.language == language]
    if not matches:
        return key
    return next((v.key for v in matches if v.gender == preferred.gender), matches[0].key)


async def stream(text: str, key: str, *, phone: bool) -> AsyncIterator[bytes]:
    voice = VOICES[key]
    account = os.getenv("PLIVO_AUTH_ID", "").strip()
    token = os.getenv("PLIVO_AUTH_TOKEN", "").strip()
    if not account or not token:
        raise KoyalError("Koyal requires PLIVO_AUTH_ID and PLIVO_AUTH_TOKEN.")
    if not text.strip() or len(text) > 20000:
        raise KoyalError("Koyal requires 1 to 20,000 characters.")
    payload = {
        "model_id": "koyal-v1", "voice_id": voice.voice_id, "language": voice.language,
        "text": text, "output_format": PHONE if phone else MP3,
    }
    if phone and voice.language == "ta":
        try:
            pace = float(os.getenv("KOYAL_TAMIL_PACE", "1.04"))
        except ValueError:
            pace = 1.04
        payload["pace"] = pace if 0.7 <= pace <= 1.2 else 1.04
    url = f"https://api.plivo.com/v1/Account/{account}/TTS/"
    received = False
    try:
        client = _get_client()
        async with client.stream("POST", url, auth=(account, token), json=payload) as response:
                if response.status_code != 200:
                    raise KoyalError(f"Koyal synthesis failed (HTTP {response.status_code}).")
                content_type = response.headers.get("content-type", "").lower()
                if "json" in content_type or content_type.startswith("text/"):
                    raise KoyalError("Koyal returned an invalid audio response.")
                async for chunk in response.aiter_bytes(chunk_size=800 if phone else None):
                    if chunk:
                        received = True
                        yield chunk
    except httpx.HTTPError:
        raise KoyalError("Could not reach Plivo Koyal.") from None
    if not received:
        raise KoyalError("Koyal returned empty audio.")


async def synthesize(text: str, key: str, *, phone: bool) -> bytes:
    return b"".join([part async for part in stream(text, key, phone=phone)])

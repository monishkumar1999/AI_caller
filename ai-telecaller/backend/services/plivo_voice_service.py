"""Plivo <GetInput> speech recognition + Plivo Koyal TTS voice service."""
import asyncio
import io
import logging
import os
from urllib.parse import urlencode

import av
from plivo import xml as plivoxml

from services import call_service
from services.voice_service import synthesize_speech

logger = logging.getLogger(__name__)

_PLIVO_ASR_LOCALES: dict[str, str] = {
    "ta": "ta-IN",
    "hi": "hi-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "bn": "bn-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
    "en": "en-IN",
}

_POLLY_FALLBACKS: dict[str, str] = {
    "ta-IN": "Polly.Valluvar",
    "hi-IN": "Polly.Aditi",
    "en-IN": "Polly.Aditi",
}


def use_plivo_getinput(record: dict | None = None) -> bool:
    """Use Plivo <GetInput> when selected via stt_provider='plivo' or PLIVO_STT=true (non-Tamil)."""
    stt = ((record or {}).get("stt_provider") or "").strip().lower()
    if stt == "plivo":
        return True
    if os.getenv("PLIVO_STT", "false").strip().lower() != "true":
        return False
    return call_service.call_language(record).lower() != "ta"


def plivo_asr_language(record: dict | None = None) -> str:
    """Resolve the Plivo <GetInput> BCP-47 speech recognition locale (avoiding ta-IN which Plivo rejects)."""
    lang = call_service.call_language(record).lower()
    if lang == "ta":
        return os.getenv("PLIVO_DEFAULT_ASR_LANG", "en-IN").strip() or "en-IN"
    return _PLIVO_ASR_LOCALES.get(lang, os.getenv("PLIVO_DEFAULT_ASR_LANG", "en-IN").strip() or "en-IN")


def _speech_hints() -> str:
    return (
        os.getenv("PLIVO_SPEECH_HINTS", "").strip()
        or os.getenv("STT_PROMPT", "").strip()
        or call_service.company_name()
    )


def _polly_fallback_voice(language: str) -> str:
    return os.getenv("PLIVO_FALLBACK_VOICE", "").strip() or _POLLY_FALLBACKS.get(language, "Polly.Aditi")


def _append_prompt(parent: plivoxml.GetInputElement | plivoxml.ResponseElement, prompt_text: str, audio_url: str | None, language: str) -> None:
    if audio_url:
        parent.add_play(audio_url)
    else:
        parent.add_speak(prompt_text, voice=_polly_fallback_voice(language), language=language)


def _public_base_url() -> str:
    return os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")


def _wav_to_mp3(wav_bytes: bytes) -> bytes:
    """Transcode RIFF/WAV bytes (e.g. Sarvam or Piper TTS) to real MP3 for Plivo <Play>."""
    buf = io.BytesIO(wav_bytes)
    out = io.BytesIO()
    with av.open(buf, "r") as inp:
        in_stream = inp.streams.audio[0]
        rate = int(in_stream.rate or 22050)
        with av.open(out, "w", format="mp3") as enc:
            st = enc.add_stream("libmp3lame", rate=rate)
            st.cctx.layout = "mono"
            for frame in inp.decode(audio=0):
                frame.pts = None
                for pkt in st.encode(frame):
                    enc.mux(pkt)
            for pkt in st.encode(None):
                enc.mux(pkt)
    return out.getvalue()


async def synthesize_plivo_clip(text: str, voice: str | None = None) -> str | None:
    """Synthesize reply audio (Sarvam / Plivo Koyal / Edge / Piper) and return its public MP3 URL."""
    base_url = _public_base_url()
    if not base_url or not text.strip():
        return None
    try:
        audio_bytes, _ = await asyncio.wait_for(synthesize_speech(text, voice), timeout=8.0)
        if audio_bytes.startswith(b"RIFF"):
            audio_bytes = await asyncio.to_thread(_wav_to_mp3, audio_bytes)
        clip_id = call_service.cache_audio(audio_bytes)
        return f"{base_url}/api/calls/audio/{clip_id}.mp3"
    except Exception as exc:
        logger.warning("Plivo TTS clip synthesis failed (%s), falling back to <Speak>", type(exc).__name__)
        return None


def build_getinput_xml(
    *,
    action_url: str,
    retry_url: str,
    prompt_text: str,
    audio_url: str | None,
    language: str,
    timeout_sec: int = 20,
) -> str:
    """Build Plivo <Response><GetInput inputType='speech'> XML using the official Plivo SDK."""
    response = plivoxml.ResponseElement()
    get_input = plivoxml.GetInputElement(
        action=action_url,
        method="POST",
        input_type="speech",
        execution_timeout=timeout_sec,
        language=language,
        hints=_speech_hints(),
        redirect=True,
    )
    _append_prompt(get_input, prompt_text, audio_url, language)
    response.add(get_input)
    response.add(plivoxml.RedirectElement(retry_url, method="POST"))
    return response.to_string()


def build_hangup_xml(prompt_text: str, audio_url: str | None, language: str) -> str:
    """Play a final farewell message and hang up the Plivo call cleanly."""
    response = plivoxml.ResponseElement()
    _append_prompt(response, prompt_text, audio_url, language)
    response.add(plivoxml.HangupElement())
    return response.to_string()


async def handle_plivo_answer(call_id: str, inbound: bool) -> str:
    """Handle Plivo answer webhook: greet the caller with Koyal TTS and listen via <GetInput>."""
    base_url = _public_base_url()
    call_record = (await call_service.get_phone_call(call_id)) if call_id else {}
    call_record = call_record or {"id": call_id}
    greeting = await call_service.start_conversation(call_id, call_record, inbound)

    voice = call_record.get("voice") or None
    language = plivo_asr_language(call_record)
    audio_url = await synthesize_plivo_clip(greeting, voice)
    action_url = f"{base_url}/api/calls/plivo/turn?{urlencode({'call_id': call_id})}"
    retry_url = f"{base_url}/api/calls/plivo/turn?{urlencode({'call_id': call_id, 'retry': '1'})}"
    return build_getinput_xml(
        action_url=action_url,
        retry_url=retry_url,
        prompt_text=greeting,
        audio_url=audio_url,
        language=language,
    )


async def handle_plivo_speech_turn(call_id: str, params: dict[str, str], retry: int = 0) -> str:
    """Process Plivo <GetInput> speech callback via LangGraph RAG + Koyal TTS."""
    base_url = _public_base_url()
    call_record = (await call_service.get_phone_call(call_id)) if call_id else {}
    call_record = call_record or {"id": call_id}
    voice = call_record.get("voice") or None
    language = plivo_asr_language(call_record)
    action_url = f"{base_url}/api/calls/plivo/turn?{urlencode({'call_id': call_id})}"

    user_text = (params.get("Speech") or params.get("SpeechResult") or "").strip()
    raw_conf = params.get("SpeechConfidenceScore", "")
    try:
        confidence = float(raw_conf) if raw_conf else 1.0
    except ValueError:
        confidence = 1.0
    logger.info("Plivo ASR (%s) call=%s retry=%d conf=%.2f text=%r", language, call_id, retry, confidence, user_text)

    if not user_text:
        if retry >= 2:
            farewell = call_service.farewell_text(call_record)
            audio_url = await synthesize_plivo_clip(farewell, voice)
            return build_hangup_xml(farewell, audio_url, language)
        prompt = call_service.silence_text(call_record, retry)
        audio_url = await synthesize_plivo_clip(prompt, voice)
        next_retry_url = f"{base_url}/api/calls/plivo/turn?{urlencode({'call_id': call_id, 'retry': str(retry + 1)})}"
        return build_getinput_xml(
            action_url=action_url,
            retry_url=next_retry_url,
            prompt_text=prompt,
            audio_url=audio_url,
            language=language,
            timeout_sec=14,
        )

    min_conf = float(os.getenv("PLIVO_MIN_CONFIDENCE", "0.35"))
    if confidence < min_conf or call_service.unclear_turn(user_text, call_record):
        reply = await call_service.ask_again(call_id, call_record, retry + 1)
        goodbye = False
    else:
        reply = await call_service.conversation_turn(call_id, call_record, user_text)
        goodbye = call_service.is_goodbye(user_text)

    audio_url = await synthesize_plivo_clip(reply, voice)
    if goodbye:
        return build_hangup_xml(reply, audio_url, language)

    silence_retry_url = f"{base_url}/api/calls/plivo/turn?{urlencode({'call_id': call_id, 'retry': '1'})}"
    return build_getinput_xml(
        action_url=action_url,
        retry_url=silence_retry_url,
        prompt_text=reply,
        audio_url=audio_url,
        language=language,
    )

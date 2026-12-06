import asyncio
import base64
import html
import io
import json
import os
import uuid
import wave
from typing import Any
from urllib.parse import urlencode

import av
import httpx
import numpy as np
import psycopg
from fastapi import WebSocket, WebSocketDisconnect

from graph.state import TelecallerState
from graph.workflow import telecaller_graph
from services import chat_store
from services.chat_store import _pg_conninfo
from services.llm_service import CONTEXT_PRESETS, resolve_llm_config, validate_provider_key
from services.voice_service import synthesize_speech, transcribe_audio


def get_twilio_status() -> dict[str, Any]:
    """Return Twilio outbound calling configuration readiness without exposing secrets."""
    required = {
        "TWILIO_ACCOUNT_SID": os.getenv("TWILIO_ACCOUNT_SID", "").strip(),
        "TWILIO_AUTH_TOKEN": os.getenv("TWILIO_AUTH_TOKEN", "").strip(),
        "TWILIO_FROM_NUMBER": os.getenv("TWILIO_FROM_NUMBER", "").strip(),
        "PUBLIC_BASE_URL": os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/"),
    }
    missing = [key for key, val in required.items() if not val]
    return {
        "configured": len(missing) == 0,
        "missing": missing,
        "from_number": required["TWILIO_FROM_NUMBER"],
        "public_base_url": required["PUBLIC_BASE_URL"],
    }


async def ensure_phone_calls_table() -> None:
    """Create or migrate the phone_calls table for outbound call tracking."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS phone_calls (
                    id UUID PRIMARY KEY,
                    call_sid TEXT,
                    to_number TEXT NOT NULL,
                    customer_name TEXT NOT NULL DEFAULT '',
                    purpose TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    context_mode TEXT NOT NULL DEFAULT 'low',
                    voice TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'queued',
                    transcript TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS model TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS context_mode TEXT NOT NULL DEFAULT 'low';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS voice TEXT NOT NULL DEFAULT '';
                CREATE INDEX IF NOT EXISTS idx_phone_calls_created
                    ON phone_calls(created_at DESC);
                """
            )
        await conn.commit()


async def list_phone_calls() -> list[dict[str, Any]]:
    """List recent outbound phone calls ordered newest first."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, call_sid, to_number, customer_name, purpose,
                       provider, model, context_mode, voice, status, transcript, created_at
                FROM phone_calls
                ORDER BY created_at DESC
                LIMIT 50;
                """
            )
            rows = await cur.fetchall()
    return [
        {
            "id": str(row[0]),
            "call_sid": row[1] or "",
            "to_number": row[2],
            "customer_name": row[3],
            "purpose": row[4],
            "provider": row[5],
            "model": row[6],
            "context_mode": row[7] or "low",
            "voice": row[8],
            "status": row[9],
            "transcript": row[10],
            "created_at": row[11].isoformat(),
        }
        for row in rows
    ]


def _is_valid_uuid(val: str | None) -> bool:
    if not val:
        return False
    try:
        uuid.UUID(val)
        return True
    except ValueError:
        return False


async def get_phone_call(call_id: str) -> dict[str, Any] | None:
    """Fetch a single phone call record by UUID."""
    if not _is_valid_uuid(call_id):
        return None
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, call_sid, to_number, customer_name, purpose,
                       provider, model, context_mode, voice, status, transcript, created_at
                FROM phone_calls
                WHERE id = %s;
                """,
                (call_id,),
            )
            row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": str(row[0]),
        "call_sid": row[1] or "",
        "to_number": row[2],
        "customer_name": row[3],
        "purpose": row[4],
        "provider": row[5],
        "model": row[6],
        "context_mode": row[7] or "low",
        "voice": row[8],
        "status": row[9],
        "transcript": row[10],
        "created_at": row[11].isoformat(),
    }


async def update_phone_call_status(
    *,
    call_id: str | None = None,
    call_sid: str | None = None,
    status: str,
    transcript_line: str | None = None,
) -> None:
    """Update status and optionally append a transcript line for a call."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            if call_id and _is_valid_uuid(call_id):
                if transcript_line:
                    await cur.execute(
                        """
                        UPDATE phone_calls
                        SET status = %s,
                            transcript = CASE WHEN transcript = '' THEN %s ELSE transcript || E'\n' || %s END,
                            updated_at = NOW()
                        WHERE id = %s;
                        """,
                        (status, transcript_line, transcript_line, call_id),
                    )
                else:
                    await cur.execute(
                        "UPDATE phone_calls SET status = %s, updated_at = NOW() WHERE id = %s;",
                        (status, call_id),
                    )
            elif call_sid:
                await cur.execute(
                    "UPDATE phone_calls SET status = %s, updated_at = NOW() WHERE call_sid = %s;",
                    (status, call_sid),
                )
        await conn.commit()


async def create_outbound_call(
    *,
    to_number: str,
    customer_name: str = "",
    purpose: str = "",
    provider: str | None = None,
    model: str | None = None,
    context_mode: str = "low",
    voice: str | None = None,
) -> dict[str, Any]:
    """Initiate a real outbound phone call via Twilio Voice REST API."""
    cfg = get_twilio_status()
    if not cfg["configured"]:
        raise ValueError(
            "Twilio is not configured. Missing in .env: " + ", ".join(cfg["missing"])
        )

    clean_to = to_number.strip()
    if not clean_to.startswith("+") or len(clean_to) < 8:
        raise ValueError("Phone number must be in E.164 format, e.g. +919841700071.")

    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_number = cfg["from_number"]
    base_url = cfg["public_base_url"]

    clean_mode = context_mode if context_mode in CONTEXT_PRESETS else "low"
    clean_provider = (provider or "").strip()
    clean_model = (model or "").strip()
    clean_voice = (voice or "").strip()

    call_id = str(uuid.uuid4())
    twiml_url = f"{base_url}/api/calls/twiml?{urlencode({'call_id': call_id})}"
    status_url = f"{base_url}/api/calls/status?{urlencode({'call_id': call_id})}"

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json",
            auth=(account_sid, auth_token),
            data={
                "To": clean_to,
                "From": from_number,
                "Url": twiml_url,
                "StatusCallback": status_url,
                "StatusCallbackEvent": ["initiated", "ringing", "answered", "completed"],
            },
        )
    if resp.status_code >= 400:
        raise RuntimeError(f"Twilio API error ({resp.status_code}): {resp.text}")

    twilio_data = resp.json()
    call_sid = twilio_data.get("sid", "")
    initial_status = twilio_data.get("status", "queued")

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO phone_calls (
                    id, call_sid, to_number, customer_name, purpose,
                    provider, model, context_mode, voice, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, call_sid, to_number, customer_name, purpose,
                          provider, model, context_mode, voice, status, transcript, created_at;
                """,
                (
                    call_id,
                    call_sid,
                    clean_to,
                    customer_name.strip(),
                    purpose.strip(),
                    clean_provider,
                    clean_model,
                    clean_mode,
                    clean_voice,
                    initial_status,
                ),
            )
            row = await cur.fetchone()
        await conn.commit()

    return {
        "id": str(row[0]),
        "call_sid": row[1] or "",
        "to_number": row[2],
        "customer_name": row[3],
        "purpose": row[4],
        "provider": row[5],
        "model": row[6],
        "context_mode": row[7] or "low",
        "voice": row[8],
        "status": row[9],
        "transcript": row[10],
        "created_at": row[11].isoformat(),
    }


_CALL_AUDIO_CACHE: dict[str, bytes] = {}
_CALL_HISTORIES: dict[str, list[dict[str, str]]] = {}


def _cache_audio(audio_bytes: bytes) -> str:
    """Store synthesized MP3 bytes briefly for Twilio <Play> retrieval."""
    if len(_CALL_AUDIO_CACHE) > 100:
        oldest_key = next(iter(_CALL_AUDIO_CACHE))
        _CALL_AUDIO_CACHE.pop(oldest_key, None)
    clip_id = uuid.uuid4().hex
    _CALL_AUDIO_CACHE[clip_id] = audio_bytes
    return clip_id


def get_cached_audio(clip_id: str) -> bytes | None:
    """Retrieve cached MP3 bytes by clip ID."""
    return _CALL_AUDIO_CACHE.get(clip_id)


_GOODBYE_HINTS = (
    "bye",
    "goodbye",
    "good bye",
    "see you",
    "hang up",
    "cut the call",
    "end the call",
    "no thanks",
    "nothing else",
    "that is all",
    "thats all",
    "that's all",
)


def _is_goodbye(text: str) -> bool:
    cleaned = text.strip().lower().rstrip("!?., ")
    return any(hint in cleaned for hint in _GOODBYE_HINTS)


def _telecaller_system_hint(customer_name: str, purpose: str) -> str:
    return (
        f"You are a warm, polite, natural-sounding human telecaller from Mic and Mac Solutions"
        f"{f' speaking with {customer_name}' if customer_name else ''}. "
        f"{f'Call purpose: {purpose}. ' if purpose else ''}"
        "Speak as part of the company ('we', 'our office', 'our DevOps Lead'). "
        "CRITICAL RULES FOR PHONE CALLS: "
        "1) NEVER say 'uploaded knowledge base', 'knowledge base', 'documents', or 'context'—the caller is on a phone call and cannot see any files. "
        "2) If a detail is not in the provided info, warmly say 'I don't have that detail handy right now, would you like me to arrange a quick callback from our team?' "
        "3) The caller's words come from phone speech-to-text and may have misheard words (e.g. 'debate lead' or 'devops delete' means 'DevOps Lead'; 'mic and mac' means 'Mic and Mac Solutions'). Always infer the intended meaning naturally. "
        "4) Reply in 1 to 2 smooth, sweet spoken sentences (under 35 words). Never use line breaks, bullet points, markdown, or '&' (write 'and'). "
        "5) Remember everything already shared in this call."
    )


def _resolve_call_llm(call_record: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Use the call's configured provider/model (preferring low-latency Groq for live calls)."""
    req_provider = (call_record or {}).get("provider", "").strip().lower()
    req_model = (call_record or {}).get("model", "").strip()
    if req_provider and req_provider != "openrouter":
        try:
            provider, model = resolve_llm_config(req_provider, req_model or None)
            return provider, model, validate_provider_key(provider)
        except ValueError:
            pass
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq", "openai/gpt-oss-120b", os.getenv("GROQ_API_KEY", "").strip()
    provider, model = resolve_llm_config()
    return provider, model, validate_provider_key(provider)


async def _get_or_restore_history(call_id: str, call_record: dict[str, Any] | None) -> list[dict[str, str]]:
    """Return in-memory call history or restore it from PostgreSQL chat_store."""
    key = call_id or "default"
    if key in _CALL_HISTORIES:
        return _CALL_HISTORIES[key]

    customer_name = (call_record or {}).get("customer_name", "")
    purpose = (call_record or {}).get("purpose", "")
    hist: list[dict[str, str]] = [
        {"role": "system", "content": _telecaller_system_hint(customer_name, purpose)}
    ]
    if _is_valid_uuid(call_id):
        try:
            conv = await chat_store.get_conversation(call_id)
            if conv and isinstance(conv.get("messages"), list):
                for msg in conv["messages"]:
                    role = msg.get("role")
                    content = msg.get("content", "")
                    if role in ("user", "assistant") and content:
                        hist.append({"role": role, "content": content})
        except Exception as exc:
            print(f"[CALL MEM] restore failed: {exc}", flush=True)
    _CALL_HISTORIES[key] = hist
    return hist


_SPEECH_HINTS = "Mic and Mac Solutions, Ramkumar Asokan, Monishkumar, DevOps lead, Medhini Selvaraj, Choolaimedu, Chennai, CRM, ERP, FSA, SEP, EBA, LRM, appointment, demo, callback"


async def build_twiml_gather_response(call_id: str) -> str:
    """Build HTTPS TwiML using <Gather input='speech'> + <Play> (reliable over ngrok & Trial)."""
    base_url = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    call_record = await get_phone_call(call_id) if call_id else None
    customer_name = call_record["customer_name"] if call_record else ""
    purpose = call_record["purpose"] if call_record else ""
    voice = (call_record or {}).get("voice") or None

    history = await _get_or_restore_history(call_id, call_record)
    greeting = (
        f"Hello{f' {customer_name}' if customer_name else ''}! I am calling from Mic and Mac Solutions. "
        f"{purpose or 'How may I help you today?'}"
    ).strip()

    if call_id:
        history.append({"role": "assistant", "content": greeting})
        await update_phone_call_status(
            call_id=call_id, status="in-progress", transcript_line=f"AI: {greeting}"
        )
        if _is_valid_uuid(call_id):
            try:
                provider, model, _ = _resolve_call_llm(call_record)
                await chat_store.save_user_turn(
                    conversation_id=call_id,
                    title_seed=f"Phone Call: {customer_name or call_record['to_number']}" if call_record else "Phone Call",
                    provider=provider,
                    model=model,
                    user_message=f"[Outbound Call Started to {customer_name or 'Caller'}]",
                )
                await chat_store.save_assistant_turn(call_id, greeting, [])
            except Exception as exc:
                print(f"[CALL MEM] greeting save failed: {exc}", flush=True)

    action_url = f"{base_url}/api/calls/turn?{urlencode({'call_id': call_id})}"
    retry_url = f"{base_url}/api/calls/turn?{urlencode({'call_id': call_id, 'retry': '1'})}"
    prompt_xml = f'<Say voice="Polly.Aditi" language="en-IN">{html.escape(greeting)}</Say>'
    try:
        audio_bytes, _ = await asyncio.wait_for(synthesize_speech(greeting, voice), timeout=2.5)
        clip_id = _cache_audio(audio_bytes)
        prompt_xml = f"<Play>{html.escape(f'{base_url}/api/calls/audio/{clip_id}.mp3')}</Play>"
    except Exception as exc:
        print(f"[CALL TTS] greeting fallback to <Say>: {exc}", flush=True)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Gather input="speech" action="{html.escape(action_url, quote=True)}" method="POST" timeout="12" speechTimeout="auto" language="en-IN" hints="{_SPEECH_HINTS}">'
        f"{prompt_xml}"
        "</Gather>"
        f'<Redirect method="POST">{html.escape(retry_url)}</Redirect>'
        "</Response>"
    )


async def handle_twilio_speech_turn(call_id: str, speech_result: str, retry: int = 0) -> str:
    """Process caller speech via LangGraph with persistent memory & Low/High context presets."""
    base_url = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    action_url = f"{base_url}/api/calls/turn?{urlencode({'call_id': call_id})}"
    next_retry_url = f"{base_url}/api/calls/turn?{urlencode({'call_id': call_id, 'retry': str(retry + 1)})}"
    user_text = speech_result.strip()

    if not user_text:
        prompt = (
            "Are you still there? Please go ahead whenever you are ready."
            if retry == 0
            else "I am still here and listening. Feel free to speak or hang up anytime."
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f'<Gather input="speech" action="{html.escape(action_url, quote=True)}" method="POST" timeout="15" speechTimeout="auto" language="en-IN" hints="{_SPEECH_HINTS}">'
            f'<Say voice="Polly.Aditi" language="en-IN">{prompt}</Say>'
            "</Gather>"
            f'<Redirect method="POST">{html.escape(next_retry_url)}</Redirect>'
            "</Response>"
        )

    call_record = await get_phone_call(call_id) if call_id else None
    voice = (call_record or {}).get("voice") or None
    context_mode = (call_record or {}).get("context_mode", "low")
    preset = CONTEXT_PRESETS.get(context_mode, CONTEXT_PRESETS["low"])
    provider, model, api_key = _resolve_call_llm(call_record)

    if call_id:
        await update_phone_call_status(
            call_id=call_id, status="in-progress", transcript_line=f"Caller: {user_text}"
        )

    history = await _get_or_restore_history(call_id, call_record)

    if _is_goodbye(user_text):
        farewell = "It was lovely speaking with you from Mic and Mac Solutions. Have a wonderful day ahead!"
        if call_id:
            await update_phone_call_status(
                call_id=call_id, status="in-progress", transcript_line=f"AI: {farewell}"
            )
        prompt_xml = f'<Say voice="Polly.Aditi" language="en-IN">{html.escape(farewell)}</Say>'
        try:
            audio_bytes, _ = await asyncio.wait_for(synthesize_speech(farewell, voice), timeout=1.8)
            clip_id = _cache_audio(audio_bytes)
            prompt_xml = f"<Play>{html.escape(f'{base_url}/api/calls/audio/{clip_id}.mp3')}</Play>"
        except Exception as exc:
            print(f"[CALL TTS] farewell fallback: {exc}", flush=True)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f'<Gather input="speech" action="{html.escape(action_url, quote=True)}" method="POST" timeout="15" speechTimeout="auto" language="en-IN" hints="{_SPEECH_HINTS}">'
            f"{prompt_xml}"
            "</Gather>"
            f'<Redirect method="POST">{html.escape(next_retry_url)}</Redirect>'
            "</Response>"
        )

    reply = "I am so sorry, could you please repeat that once more?"
    sources: list[str] = []
    is_booking_flow = any(
        kw in (m.get("content", "").lower())
        for m in history
        for kw in ("appointment", "book", "schedule", "demo", "callback")
    )

    if _is_valid_uuid(call_id):
        try:
            await chat_store.save_user_turn(
                conversation_id=call_id,
                title_seed=f"Phone Call: {(call_record or {}).get('customer_name') or user_text}",
                provider=provider,
                model=model,
                user_message=user_text,
            )
        except Exception as exc:
            print(f"[CALL MEM] save_user_turn failed: {exc}", flush=True)

    try:
        state: TelecallerState = {
            "conversation_id": call_id or str(uuid.uuid4()),
            "user_message": user_text,
            "history": history,
            "provider": provider,
            "model": model,
            "api_key": api_key,
            "requested_agent": "support_scheduler" if is_booking_flow else "auto",
            "history_limit": preset.history_limit,
            "top_k": max(preset.top_k, 5),
            "max_tokens": 140,
        }
        result = await asyncio.wait_for(
            telecaller_graph.ainvoke(
                state, config={"configurable": {"thread_id": call_id or str(uuid.uuid4())}}
            ),
            timeout=4.5,
        )
        reply = (result.get("reply") or reply).strip()
        reply = " ".join(reply.replace("&", " and ").split())
        sources = result.get("sources") or []
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
    except Exception as exc:
        print(f"[CALL TURN] LangGraph failed: {exc}", flush=True)

    if call_id:
        await update_phone_call_status(
            call_id=call_id, status="in-progress", transcript_line=f"AI: {reply}"
        )
        if _is_valid_uuid(call_id):
            try:
                await chat_store.save_assistant_turn(call_id, reply, sources)
            except Exception as exc:
                print(f"[CALL MEM] save_assistant_turn failed: {exc}", flush=True)

    prompt_xml = f'<Say voice="Polly.Aditi" language="en-IN">{html.escape(reply)}</Say>'
    try:
        audio_bytes, _ = await asyncio.wait_for(synthesize_speech(reply, voice), timeout=1.8)
        clip_id = _cache_audio(audio_bytes)
        prompt_xml = f"<Play>{html.escape(f'{base_url}/api/calls/audio/{clip_id}.mp3')}</Play>"
    except Exception as exc:
        print(f"[CALL TTS] turn fallback to <Say>: {exc}", flush=True)

    silence_retry_url = f"{base_url}/api/calls/turn?{urlencode({'call_id': call_id, 'retry': '1'})}"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Gather input="speech" action="{html.escape(action_url, quote=True)}" method="POST" timeout="10" speechTimeout="auto" language="en-IN" hints="{_SPEECH_HINTS}">'
        f"{prompt_xml}"
        "</Gather>"
        f'<Redirect method="POST">{html.escape(silence_retry_url)}</Redirect>'
        "</Response>"
    )


def build_twiml_stream_response(call_id: str) -> str:
    """Build TwiML XML that connects the live call audio to WS /ws/call."""
    base_url = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    ws_base = base_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    ws_url = f"{ws_base}/ws/call"
    param_xml = f'<Parameter name="call_id" value="{call_id}" />' if call_id else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        "<Connect>"
        f'<Stream url="{ws_url}">{param_xml}</Stream>'
        "</Connect>"
        "</Response>"
    )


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
        mask = mag >= (0x84 << exp)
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


def _audio_bytes_to_ulaw_8k(audio_bytes: bytes) -> bytes:
    """Decode TTS audio (MP3/WAV) and resample to 8kHz mono mu-law for Twilio."""
    container = av.open(io.BytesIO(audio_bytes))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=8000)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray().reshape(-1))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return b""
    pcm = np.concatenate(chunks).astype(np.int16)
    return _pcm16_to_ulaw(pcm)


async def _send_tts_to_twilio(
    websocket: WebSocket, stream_sid: str, text: str, voice: str | None = None
) -> None:
    audio_bytes, _ = await synthesize_speech(text, voice)
    ulaw_bytes = await asyncio.to_thread(_audio_bytes_to_ulaw_8k, audio_bytes)
    chunk_size = 160  # 20ms at 8kHz mu-law
    for i in range(0, len(ulaw_bytes), chunk_size):
        frame = ulaw_bytes[i : i + chunk_size]
        payload = base64.b64encode(frame).decode("ascii")
        await websocket.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": payload},
                }
            )
        )
        await asyncio.sleep(0.018)


async def handle_twilio_media_stream(websocket: WebSocket, call_id: str | None = None) -> None:
    """Handle bi-directional Twilio Media Stream audio with LangGraph RAG + Booking."""
    await websocket.accept()
    print(f"[CALL WS] connected (initial call_id={call_id})", flush=True)

    active_call_id = call_id
    customer_name = ""
    purpose = ""

    provider, model = resolve_llm_config()
    api_key = validate_provider_key(provider)

    history: list[dict[str, str]] = []
    stream_sid = ""
    pcm_buffer: list[np.ndarray] = []
    speech_frames = 0
    silence_frames = 0
    processing = False

    async def process_caller_turn(pcm_audio: np.ndarray) -> None:
        nonlocal processing
        processing = True
        try:
            wav_bytes = _pcm16_8k_to_wav_bytes(pcm_audio)
            user_text, _ = await transcribe_audio(wav_bytes, "call.wav")
            user_text = user_text.strip()
            if not user_text:
                return

            if active_call_id:
                await update_phone_call_status(
                    call_id=active_call_id,
                    status="in-progress",
                    transcript_line=f"Caller: {user_text}",
                )

            state: TelecallerState = {
                "conversation_id": active_call_id or str(uuid.uuid4()),
                "user_message": user_text,
                "history": history,
                "provider": provider,
                "model": model,
                "api_key": api_key,
                "requested_agent": "auto",
                "history_limit": 8,
                "top_k": 5,
                "max_tokens": 300,
            }
            result = await telecaller_graph.ainvoke(
                state,
                config={"configurable": {"thread_id": active_call_id or str(uuid.uuid4())}},
            )
            reply = (result.get("reply") or "").strip()
            if not reply:
                return

            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply})

            if active_call_id:
                await update_phone_call_status(
                    call_id=active_call_id,
                    status="in-progress",
                    transcript_line=f"AI: {reply}",
                )

            if stream_sid:
                await _send_tts_to_twilio(websocket, stream_sid, reply)
        except Exception as exc:
            print(f"[CALL WS] turn failed: {exc}", flush=True)
        finally:
            processing = False

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                start_info = msg.get("start", {})
                stream_sid = start_info.get("streamSid", "")
                custom_params = start_info.get("customParameters") or {}
                if not active_call_id and custom_params.get("call_id"):
                    active_call_id = str(custom_params["call_id"]).strip()

                call_record = await get_phone_call(active_call_id) if active_call_id else None
                customer_name = call_record["customer_name"] if call_record else ""
                purpose = call_record["purpose"] if call_record else ""
                if customer_name or purpose:
                    history.append(
                        {
                            "role": "system",
                            "content": (
                                f"You are on a live phone call with {customer_name or 'the customer'}. "
                                f"Call purpose: {purpose or 'Assist the caller and answer questions'}. "
                                "Speak naturally in 1 to 2 short plain-text sentences."
                            ),
                        }
                    )

                if active_call_id:
                    await update_phone_call_status(call_id=active_call_id, status="in-progress")
                greeting = (
                    f"Hello {customer_name}, I am calling from Mic and Mac Solutions. "
                    f"{purpose or 'How can I help you today?'}"
                ).strip()
                history.append({"role": "assistant", "content": greeting})
                if stream_sid:
                    await _send_tts_to_twilio(websocket, stream_sid, greeting)

            elif event == "media" and not processing:
                payload = msg.get("media", {}).get("payload", "")
                if not payload:
                    continue
                ulaw_bytes = base64.b64decode(payload)
                pcm = _ulaw_to_pcm16(ulaw_bytes)
                rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))

                if rms > 350.0:
                    pcm_buffer.append(pcm)
                    speech_frames += 1
                    silence_frames = 0
                elif speech_frames > 0:
                    pcm_buffer.append(pcm)
                    silence_frames += 1
                    # ~600ms of silence after >=300ms of speech triggers turn
                    if silence_frames >= 30 and speech_frames >= 15:
                        audio_turn = np.concatenate(pcm_buffer)
                        pcm_buffer.clear()
                        speech_frames = 0
                        silence_frames = 0
                        await process_caller_turn(audio_turn)
                    elif silence_frames >= 30:
                        pcm_buffer.clear()
                        speech_frames = 0
                        silence_frames = 0

            elif event == "stop":
                if active_call_id:
                    await update_phone_call_status(call_id=active_call_id, status="completed")
                break
    except WebSocketDisconnect:
        if active_call_id:
            await update_phone_call_status(call_id=active_call_id, status="completed")

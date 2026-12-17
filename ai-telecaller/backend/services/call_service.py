import asyncio
import html
import json
import logging
import os
import re
import uuid
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlencode

import psycopg

from graph.state import TelecallerState
from graph.workflow import telecaller_graph
from services import call_audio, call_cost_service, chat_store, koyal, plivo_usage, spoken_tamil, telephony
from services.chat_store import _pg_conninfo
from services.intent_router import classify_intent
from services.llm_service import CONTEXT_PRESETS, LLM_PROVIDERS, resolve_llm_config, stream_chat_tokens, validate_provider_key
from services.voice_service import synthesize_speech, voice_for_text


logger = logging.getLogger(__name__)
FINAL_STATUSES = {"completed", "failed", "busy", "no-answer", "cancelled", "rejected"}
ACTIVE_STATUSES = {"queued", "initiated", "ringing", "in-progress"}


async def ensure_phone_calls_table() -> None:
    """Create or migrate the phone_calls table for phone call tracking."""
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
                    stt_provider TEXT NOT NULL DEFAULT '',
                    duration_seconds INTEGER NOT NULL DEFAULT 0,
                    koyal_chars INTEGER NOT NULL DEFAULT 0,
                    llm_tokens INTEGER NOT NULL DEFAULT 0,
                    sarvam_seconds REAL NOT NULL DEFAULT 0,
                    plivo_billed_inr REAL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    transcript TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS model TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS context_mode TEXT NOT NULL DEFAULT 'low';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS voice TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS stt_provider TEXT NOT NULL DEFAULT '';
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS duration_seconds INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS koyal_chars INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS llm_tokens INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS sarvam_seconds REAL NOT NULL DEFAULT 0;
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS plivo_billed_inr REAL;
                ALTER TABLE phone_calls ADD COLUMN IF NOT EXISTS do_not_call BOOLEAN NOT NULL DEFAULT FALSE;
                CREATE INDEX IF NOT EXISTS idx_phone_calls_created
                    ON phone_calls(created_at DESC);
                """
            )
        await conn.commit()


async def list_phone_calls() -> list[dict[str, Any]]:
    """List recent phone calls ordered newest first."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, call_sid, to_number, customer_name, purpose,
                       provider, model, context_mode, voice, stt_provider, status, transcript, created_at,
                       duration_seconds, koyal_chars, llm_tokens, sarvam_seconds, plivo_billed_inr
                FROM phone_calls
                ORDER BY created_at DESC
                LIMIT 50;
                """
            )
            rows = await cur.fetchall()
    return [_call_dict(row) for row in rows]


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
                       provider, model, context_mode, voice, stt_provider, status, transcript, created_at,
                       duration_seconds, koyal_chars, llm_tokens, sarvam_seconds, plivo_billed_inr
                FROM phone_calls
                WHERE id = %s;
                """,
                (call_id,),
            )
            row = await cur.fetchone()
    return _call_dict(row) if row else None


def _call_dict(row) -> dict[str, Any]:
    duration_seconds = int(row[13]) if len(row) > 13 and row[13] is not None else 0
    koyal_chars = int(row[14]) if len(row) > 14 and row[14] is not None else 0
    llm_tokens = int(row[15]) if len(row) > 15 and row[15] is not None else 0
    sarvam_seconds = float(row[16]) if len(row) > 16 and row[16] is not None else 0.0
    plivo_billed_inr = float(row[17]) if len(row) > 17 and row[17] is not None else None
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
        "stt_provider": row[9],
        "status": row[10],
        "transcript": row[11],
        "created_at": row[12].isoformat(),
        "cost": call_cost_service.compute_call_costs(
            duration_seconds=duration_seconds,
            koyal_chars=koyal_chars,
            llm_tokens=llm_tokens,
            sarvam_seconds=sarvam_seconds,
            plivo_billed_inr=plivo_billed_inr,
            provider=row[5],
            model=row[6],
        ),
    }


async def add_call_usage(
    call_id: str,
    *,
    koyal_chars: int = 0,
    llm_tokens: int = 0,
    sarvam_seconds: float = 0.0,
    duration_seconds: int | None = None,
    plivo_billed_inr: float | None = None,
) -> None:
    """Increment per-call usage counters in PostgreSQL."""
    if not _is_valid_uuid(call_id):
        return
    if not koyal_chars and not llm_tokens and not sarvam_seconds and duration_seconds is None and plivo_billed_inr is None:
        return
    try:
        async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
            await conn.execute(
                """
                UPDATE phone_calls SET
                    koyal_chars = koyal_chars + %(kc)s,
                    llm_tokens = llm_tokens + %(lt)s,
                    sarvam_seconds = sarvam_seconds + %(ss)s,
                    duration_seconds = GREATEST(duration_seconds, COALESCE(%(dur)s, 0)),
                    plivo_billed_inr = COALESCE(%(pbi)s, plivo_billed_inr),
                    updated_at = NOW()
                WHERE id = %(id)s
                """,
                {
                    "id": call_id,
                    "kc": max(0, int(koyal_chars)),
                    "lt": max(0, int(llm_tokens)),
                    "ss": max(0.0, float(sarvam_seconds)),
                    "dur": max(0, int(duration_seconds)) if duration_seconds is not None else None,
                    "pbi": max(0.0, float(plivo_billed_inr)) if plivo_billed_inr is not None else None,
                },
            )
    except Exception as exc:
        logger.debug("add_call_usage skipped (%s)", type(exc).__name__)


async def mark_do_not_call(call_id: str) -> None:
    """Record the customer's do-not-call preference in PostgreSQL."""
    if not _is_valid_uuid(call_id):
        return
    try:
        async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
            await conn.execute(
                "UPDATE phone_calls SET do_not_call = TRUE, updated_at = NOW() WHERE id = %s",
                (call_id,),
            )
    except Exception as exc:
        logger.debug("mark_do_not_call skipped (%s)", type(exc).__name__)


async def sync_plivo_call_cdr(call_id: str, call_sid: str) -> None:
    """Fetch exact provider-billed Plivo CDR amount after hangup (free read-only API)."""
    if not _is_valid_uuid(call_id) or not call_sid:
        return
    await asyncio.sleep(2.0)
    cdr = await plivo_usage.fetch_call_cdr(call_sid)
    if cdr:
        await add_call_usage(
            call_id,
            duration_seconds=cdr["duration_seconds"],
            plivo_billed_inr=cdr["plivo_billed_inr"],
        )


async def update_phone_call_status(
    *, call_id: str, status: str, call_sid: str | None = None, transcript_line: str | None = None,
) -> None:
    """Never let stale callbacks reopen calls or regress from answered to ringing."""
    if not _is_valid_uuid(call_id) or status not in ACTIVE_STATUSES | FINAL_STATUSES:
        return
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        await conn.execute(
            """
            UPDATE phone_calls SET
                call_sid = COALESCE(%(sid)s, call_sid),
                status = CASE
                    WHEN status = ANY(%(final)s) AND NOT (status = 'completed' AND %(status)s = 'failed') THEN status
                    WHEN status = 'in-progress' AND %(status)s = ANY(%(active)s) THEN status
                    WHEN status = 'ringing' AND %(status)s IN ('queued', 'initiated') THEN status
                    ELSE %(status)s END,
                transcript = concat_ws(chr(10), NULLIF(transcript, ''), %(line)s::text),
                updated_at = NOW()
            WHERE id = %(id)s
            """,
            {"id": call_id, "sid": call_sid, "status": status, "line": transcript_line,
             "final": list(FINAL_STATUSES), "active": list(ACTIVE_STATUSES)},
        )
    if status in FINAL_STATUSES:
        _outbound_audio.pop(call_id, None)
        _CALL_HISTORIES.pop(call_id, None)
        # In-memory graph checkpoints include LLM configuration. Durable messages
        # remain available through chat_store after the phone session ends.
        saver = telecaller_graph.checkpointer
        if hasattr(saver, "adelete_thread"):
            try:
                await saver.adelete_thread(call_id)
            except Exception as exc:
                logger.warning("Call %s checkpoint cleanup failed (%s)", call_id, type(exc).__name__)
    logger.info("Call %s event %s", call_id, status)


def inbound_id(provider: str, sid: str) -> str:
    # Duplicate delivery of an answer webhook must reuse the same call and conversation.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"telecaller:{provider}:{sid}"))


async def register_inbound(provider: str, sid: str, caller: str) -> str:
    call_id = inbound_id(provider, sid)
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        await conn.execute(
            """
            INSERT INTO phone_calls (id, call_sid, to_number, status)
            VALUES (%s, %s, %s, 'in-progress') ON CONFLICT (id) DO NOTHING
            """,
            (call_id, sid, caller or "anonymous"),
        )
    return call_id


async def create_outbound_call(
    *,
    to_number: str,
    customer_name: str = "",
    purpose: str = "",
    provider: str | None = None,
    model: str | None = None,
    context_mode: str = "low",
    voice: str | None = None,
    stt_provider: str | None = None,
) -> dict[str, Any]:
    carrier, cfg = telephony.configuration()
    if not carrier:
        raise ValueError("Check telephony settings in .env: " + ", ".join(cfg["missing"]))
    clean_to = to_number.strip()
    if not re.fullmatch(r"\+[1-9][0-9]{7,14}", clean_to):
        raise ValueError("Phone number must be in E.164 format with a leading +.")

    call_id = str(uuid.uuid4())
    # Prepare the exact greeting before dialing, even if the customer picks up
    # on the first ring. Never start a paid call if synthesis has failed.
    audio = None
    if carrier.name == "plivo" and (stt_provider or "").strip().lower() != "plivo" and os.getenv("PLIVO_STT", "false").strip().lower() != "true":
        try:
            audio = await prepare_outbound_greeting({
                "customer_name": customer_name.strip(), "purpose": purpose.strip(),
                "voice": (voice or "").strip(),
            })
        except Exception as exc:
            logger.warning("Greeting preparation failed (%s)", type(exc).__name__)
            raise ValueError("Could not prepare the voice greeting. No call was placed.") from None

    # Commit first. Ring/answer callbacks can arrive before the dial response.
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        await conn.execute(
            """
            INSERT INTO phone_calls (id, to_number, customer_name, purpose, provider, model, context_mode, voice, stt_provider)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (call_id, clean_to, customer_name.strip(), purpose.strip(), (provider or "").strip(),
             (model or "").strip(), context_mode if context_mode in CONTEXT_PRESETS else "low",
             (voice or "").strip(), (stt_provider or "").strip().lower()),
        )
    if audio:
        _outbound_audio[call_id] = audio
        # Bound retention if a carrier never opens a stream or sends a callback.
        asyncio.get_running_loop().call_later(180, _outbound_audio.pop, call_id, None)
    try:
        request_id = await carrier.dial(call_id, clean_to)
    except RuntimeError as exc:
        logger.warning("%s dial %s: %s", carrier.name, call_id, exc)
        # A callback can still arrive after an HTTP timeout or server error.
        status = "unknown" if isinstance(exc, telephony.UnconfirmedDial) else "failed"
        if status == "failed":
            _outbound_audio.pop(call_id, None)
        async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
            await conn.execute(
                "UPDATE phone_calls SET status = %s, updated_at = NOW() WHERE id = %s AND status = 'queued'",
                (status, call_id),
            )
        raise

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        cur = await conn.execute(
            """
            UPDATE phone_calls SET call_sid = COALESCE(call_sid, %s)
            WHERE id = %s RETURNING id, call_sid, to_number, customer_name, purpose,
                provider, model, context_mode, voice, stt_provider, status, transcript, created_at,
                duration_seconds, koyal_chars, llm_tokens, sarvam_seconds, plivo_billed_inr
            """,
            (request_id, call_id),
        )
        return _call_dict(await cur.fetchone())


_CALL_AUDIO_CACHE: dict[str, bytes] = {}
_CALL_HISTORIES: dict[str, list[dict[str, str]]] = {}


def cache_audio(audio_bytes: bytes) -> str:
    """Store synthesized MP3 bytes briefly for carrier <Play> retrieval."""
    if len(_CALL_AUDIO_CACHE) > 100:
        oldest_key = next(iter(_CALL_AUDIO_CACHE))
        _CALL_AUDIO_CACHE.pop(oldest_key, None)
    clip_id = uuid.uuid4().hex
    _CALL_AUDIO_CACHE[clip_id] = audio_bytes
    return clip_id


def _cache_audio(audio_bytes: bytes) -> str:
    return cache_audio(audio_bytes)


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
    "போனை வைக்கவும்",
    "அழைப்பை முடிக்கவும்",
    "விடைபெறுகிறேன்",
    "சரி பாய்",
    "வைக்கிறேன்",
    "நன்றி பாய்",
    "போதும்",
    "அப்புறம் பேசலாம்",
    "call cut பண்ணுங்க",
    "cut பண்ணுங்க",
    "போன் வைங்க",
    "போனை வைங்க",
    "இப்போ பேச முடியாது",
    "இப்ப பேச முடியாது",
    "எனக்கு எதுவும் தேவையில்லை",
    "வேண்டாம்",
    "call disconnect பண்ணுங்க",
    "disconnect பண்ணுங்க",
    "disconnect the call",
    "okay bye",
    "ok bye",
    "अलविदा",
    "फिर बात करते हैं",
    "బై",
    "మళ్ళీ మాట్లాడుదాం",
    "ಬೈ",
    "ബായ്",
)


def is_goodbye(text: str) -> bool:
    if classify_intent(text).should_hangup:
        return True
    cleaned = " ".join(re.sub(r"[!?.,…]", " ", text.lower()).split())
    # A quoted or negated goodbye ("don't hang up") must not end the call.
    cleaned = re.sub(r"^(?:(?:please|okay|ok|thanks|thank you|சரி|நன்றி) )+", "", cleaned)
    return cleaned.removesuffix(" please") in (*_GOODBYE_HINTS, "பாய்", "போனை வைங்க", "காலை கட் பண்ணுங்க")


_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi",
    "or": "Odia", "ur": "Urdu", "ar": "Arabic", "fr": "French", "es": "Spanish",
    "de": "German", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "pt": "Portuguese",
}

_EN_PHRASES: dict[str, str] = {
    "inbound_greeting": "Hello!{company_intro} How may I help you today?",
    "outbound_greeting": "Hello{name_part}!{company_calling} {purpose_or_default}",
    "outbound_default_purpose": "How may I help you today?",
    "farewell": "It was lovely speaking with you{company_from}. Have a wonderful day ahead!",
    "repeat": "I am so sorry, could you please repeat that once more?",
    "silence_1": "Are you still there? Please go ahead whenever you are ready.",
    "silence_2": "I am still here and listening. Feel free to speak or hang up anytime.",
    "missing": "I don't have that detail handy right now, would you like me to arrange a quick callback from our team?",
}

_TA_PHRASES = {
    "inbound_greeting": "வணக்கம்!{company_ta} சொல்லுங்க, உங்களுக்கு என்ன உதவி வேணும்?",
    "outbound_greeting": "வணக்கம்{name_part}!{company_ta_calling} {purpose_or_default}",
    "outbound_default_purpose": "இப்ப பேசலாமா?",
    "farewell": "சரிங்க, உங்க நேரத்துக்கு ரொம்ப நன்றி!",
    "repeat": "சரியா கேட்கல. மறுபடியும் சொல்ல முடியுமா?",
    "silence_1": "ஹலோ, நான் பேசுறது கேட்குதா?",
    "silence_2": "நான் லைன்ல இருக்கேன். சொல்லுங்க.",
    "missing": "அந்த விவரம் இப்ப என்கிட்ட இல்ல. எங்க டீம் கால் பண்ணட்டுமா?",
}

_PHRASE_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_PHRASE_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}


def company_name() -> str:
    return os.getenv("COMPANY_NAME", "").strip()


def _company_name() -> str:
    return company_name()


def call_language(record: dict | None = None) -> str:
    """Resolve the active language code or name from CALL_LANGUAGE or voice locale."""
    override = os.getenv("CALL_LANGUAGE", "").strip()
    if override:
        return override.lower() if len(override) <= 3 else override
    voice = ((record or {}).get("voice") or os.getenv("TTS_VOICE", "ta-IN-PallaviNeural")).strip()
    if voice.startswith("sarvam:"):
        return os.getenv("SARVAM_DEFAULT_LANGUAGE", "ta").strip().lower() or "ta"
    clean = voice.removeprefix("koyal:").removeprefix("piper:").replace("_", "-").lower()
    return clean.split("-", 1)[0] or "en"


def call_language_name(record: dict | None = None) -> str:
    lang = call_language(record)
    return _LANGUAGE_NAMES.get(lang.lower(), lang)


def _get_phrases(record: dict | None = None) -> dict[str, str]:
    key = (call_language(record).lower(), _company_name())
    return _PHRASE_CACHE.get(key, _TA_PHRASES if key[0] == "ta" else _EN_PHRASES)


async def ensure_language_phrases(record: dict | None = None) -> dict[str, str]:
    """Generate and cache modern spoken call phrases via LLM for any target language."""
    lang_code = call_language(record).lower()
    company = _company_name()
    key = (lang_code, company)
    if lang_code == "en":
        return _EN_PHRASES
    if lang_code == "ta":
        return _TA_PHRASES
    if key in _PHRASE_CACHE:
        return _PHRASE_CACHE[key]

    lock = _PHRASE_LOCKS.setdefault(key, asyncio.Lock())
    async with lock:
        if key in _PHRASE_CACHE:
            return _PHRASE_CACHE[key]
        lang_name = call_language_name(record)
        try:
            provider, model, api_key = _resolve_call_llm(record)
            sys_prompt = (
                f"Generate natural, current everyday spoken {lang_name} phone telecaller phrases for '{company}'. "
                f"Use modern conversational slang—NEVER stiff or old literary/bookish phrasing, and never use '/' alternatives. "
                f"Write brand/place/tech words phonetically in {lang_name} script so TTS pronounces them smoothly. "
                "Return ONLY valid JSON with exact keys: inbound_greeting, outbound_greeting, "
                "outbound_default_purpose, farewell, repeat, silence_1, silence_2, missing. "
                "Use {name_part} and {purpose_or_default} ONLY inside outbound_greeting (never in inbound_greeting)."
            )
            user_prompt = (
                f"Language: {lang_name}\nCompany: {company}\n"
                "Generate concise, friendly 1-sentence phone phrases in JSON."
            )
            chunks: list[str] = []

            async def _collect() -> str:
                async for tok in stream_chat_tokens(
                    provider, model, api_key, sys_prompt, [], user_prompt, max_tokens_override=1200
                ):
                    chunks.append(tok)
                return "".join(chunks)

            raw = await asyncio.wait_for(_collect(), timeout=12.0)
            cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict) and all(
                    isinstance(parsed.get(k), str) and parsed[k].strip()
                    for k in _EN_PHRASES
                ):
                    # Ensure outbound_greeting keeps expected format placeholders safely.
                    out_g = parsed["outbound_greeting"]
                    if "{name_part}" not in out_g or "{purpose_or_default}" not in out_g:
                        parsed["outbound_greeting"] = (
                            f"{parsed['inbound_greeting']} {{name_part}} {{purpose_or_default}}".strip()
                        )
                    _PHRASE_CACHE[key] = {k: parsed[k].strip() for k in _EN_PHRASES}
                    logger.info("Generated %s call phrases via LLM (%s)", lang_name, model)
                    return _PHRASE_CACHE[key]
        except Exception as exc:
            logger.warning("LLM phrase generation failed for %s (%s), using fallback", lang_name, type(exc).__name__)
        return _get_phrases(record)


def tamil_voice(record: dict | None = None) -> bool:
    return call_language(record).lower() == "ta"


def farewell_text(record: dict | None = None) -> str:
    company = _company_name()
    return _get_phrases(record)["farewell"].format(
        company=company,
        company_from=f" from {company}" if company else "",
    )


def repeat_text(record: dict | None = None) -> str:
    return _get_phrases(record)["repeat"]


def unclear_turn(text: str, record: dict) -> bool:
    """Catch recognition failures before they reach retrieval, scheduling or hangup."""
    words = re.sub(r"[^\w\u0900-\u0d7f]+", " ", text.casefold()).split()
    if not words:
        return True
    if len(words) >= 3 and len(set(words)) == 1 and not words[0].isdecimal():
        return True
    if not tamil_voice(record):
        return False
    if re.search(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u4e00-\u9fff\uac00-\ud7af]", text):
        return True
    # Bare pronouns and repeated incomplete clauses have no actionable intent.
    if len(words) == 1:
        return (words[0] in {"நான்", "எனக்கு", "என்னோட", "வாருத்து"}
                or (words[0].startswith("நான்") and words[0].endswith("றேன்")))
    if words[0] != "நான்":
        return False
    if 3 <= len(words) <= 4 and len(words[-1]) >= 6 and SequenceMatcher(None, words[-2], words[-1]).ratio() >= 0.85:
        return True
    # Common incomplete recognitions from the call. Never rewrite them as a visit or goodbye.
    return len(words) == 2 and words[1] in {"விடம்", "பிருகிறேன்", "வருக்கிறேன்", "வார்க்கிறேன்"}


async def ask_again(call_id: str, record: dict, attempt: int) -> str:
    """Log the clarification without seeding the model with a guessed transcript."""
    reply = repeat_text(record)
    if tamil_voice(record) and attempt >= 2:
        reply = ("உங்க குரல் தெளிவா கேட்கல. கொஞ்சம் மெதுவா சொல்ல முடியுமா?"
                 if attempt % 2 == 0 else "எந்த விஷயமா பேசணும்னு ஒரு வரியில சொல்லுங்க.")
    if call_id:
        await update_phone_call_status(call_id=call_id, status="in-progress",
                                       transcript_line=f"Caller: [unclear speech]\nAI: {reply}")
    return reply


def silence_text(record: dict | None = None, retries: int = 0) -> str:
    phrases = _get_phrases(record)
    return phrases["silence_2"] if retries else phrases["silence_1"]


def _check_tamil_reply(user_text: str, reply: str, record: dict) -> str:
    """Keep recognition mistakes from turning into a goodbye or a change of language."""
    if not tamil_voice(record):
        return reply
    cleaned = user_text.casefold().strip(" .,!?\n")
    if re.fullmatch(r"(?:ok(?:ay)?|சரி|ஆமா|ஆமாம்|ம்)(?:[ ,]+(?:ok(?:ay)?|சரி|ஆமா|ஆமாம்|ம்))*", cleaned):
        if not re.search(r"[\u0b80-\u0bff]", reply):
            return "சரி, சொல்லுங்க. நான் கேட்டுட்டிருக்கேன்."
    if re.search(r"மீண்டும் சந்திப்போம்|நல்ல நாளை|விடைபெறுகிறேன்|நல்லபடியா அமையட்டும்|\bgoodbye\b", reply, re.I):
        return repeat_text(record)
    return spoken_tamil.spoken_reply(reply, user_text)


def build_runtime_config(call_record: dict[str, Any] | None = None, *, inbound: bool = False) -> dict[str, str]:
    """Build dynamic, company-agnostic runtime configuration separated from RAG."""
    rec = call_record or {}
    company = (rec.get("company_name") or _company_name() or "").strip()
    return {
        "agent_identity": (rec.get("agent_identity") or os.getenv("AGENT_IDENTITY", "AI Customer Relationship Executive")).strip(),
        "company_name": company,
        "company_description": (rec.get("company_description") or os.getenv("COMPANY_DESCRIPTION", "")).strip(),
        "call_purpose": (rec.get("purpose") or os.getenv("DEFAULT_CALL_PURPOSE", "")).strip(),
        "customer_name": (rec.get("customer_name") or "").strip(),
        "campaign_objective": (rec.get("campaign_objective") or os.getenv("CAMPAIGN_OBJECTIVE", "")).strip(),
        "preferred_language": call_language_name(rec),
        "call_direction": "inbound" if inbound else "outbound",
    }


def _telecaller_system_hint(
    customer_name: str, purpose: str, voice_record: dict | None = None, *, inbound: bool = False
) -> str:
    runtime = build_runtime_config(
        {**(voice_record or {}), "customer_name": customer_name or (voice_record or {}).get("customer_name", ""), "purpose": purpose or (voice_record or {}).get("purpose", "")},
        inbound=inbound,
    )
    company = runtime["company_name"]
    company_desc = runtime["company_description"]
    campaign_obj = runtime["campaign_objective"]
    lang_name = runtime["preferred_language"]
    missing_line = _get_phrases(voice_record)["missing"]
    org_label = company or "the organization configured in your runtime/knowledge base"
    direction_rule = (
        "This is an INBOUND call—the caller called you. Welcome them and help with their question. "
        if inbound
        else "This is an OUTBOUND call—YOU called the customer. NEVER say 'சொல்லுங்க என்ன விஷயம்' or ask why they called! "
        "Lead the conversation: clearly introduce who you are, your company, and the call purpose, then ask 1 short qualifying question. "
        "If the caller says 'Hello' mid-call, say 'ஹலோ, கேக்குதாங்க?' and continue naturally without restarting or repeating earlier answers. "
    )
    if tamil_voice(voice_record):
        company_rule = (
            f"Always introduce yourself as an AI Customer Relationship Executive calling on behalf of {company}. "
            if company
            else "NEVER invent or guess a company name if none is configured; refer to 'our team' until Knowledge Base context provides the company name. "
        )
        return (
            f"IDENTITY: You are {runtime['agent_identity']} representing {org_label}. {company_rule}"
            "Behave like a friendly, experienced human business consultant, NOT a telemarketing robot. "
            f"{f'Company description: {company_desc}. ' if company_desc else ''}"
            f"{f'Caller: {customer_name}. ' if customer_name else ''}"
            f"{f'Call purpose: {purpose}. ' if purpose else ''}"
            f"{f'Campaign objective: {campaign_obj}. ' if campaign_obj else ''}"
            f"{direction_rule}"
            "STYLE & FLOW: "
            "- Speak natural conversational Tamil (Tamil Nadu dialect) mixed with familiar English business words (business, operations, inventory, orders, billing, software, demo). Never use formal textbook Tamil. "
            "- Keep replies short (1-2 sentences, usually under 30 words). Ask ONLY ONE question at a time. Never repeat the same question or 'புரியுது' every turn. "
            "- Follow this consultative flow: 1) Greet and check if they have 2 minutes; 2) Ask their business industry; 3) Identify their actual daily operational problems without assuming; 4) Ask how they currently manage that process; 5) Explain a relevant solution using a concrete real-world example for their industry (never generic 'we provide custom software'); 6) Suggest a technical demo/callback ONLY after explicit interest. "
            "OBJECTIONS & RULES: "
            "- If busy: 'பரவாயில்லை சார். உங்களுக்கு எப்போ பேச வசதியா இருக்கும்?' and stop pitching. "
            "- If already using software: ask if everything is comfortable or any improvements are needed. "
            "- If not interested: politely thank them ('பரவாயில்லை சார், உங்க நேரத்துக்கு நன்றி. நல்ல நாளா அமையட்டும்.') and stop selling. "
            "- If angry/irritated: apologize immediately, stop selling, and end the call politely. "
            "- If asked pricing: explain it depends on requirements and features, and the team will share exact pricing after understanding needs—never invent prices, clients, or unconfirmed features. "
            "- Never treat 'ஆ', 'ம்ம்', 'சரி', or 'அதான்' as explicit purchase consent. If unclear, ask politely. "
            "- If asked 'யார் பேசுறது?', 'நீங்க யாரு?', 'எந்த company?', or 'எதுக்கு call பண்ணீங்க?', answer clearly from your Agent Runtime Configuration. "
            "- Return ONLY the exact spoken words with no markdown, bullets, emojis, or reasoning."
        )
    return (
        f"You are {runtime['agent_identity']} representing {org_label}"
        f"{f' speaking with {customer_name}' if customer_name else ''}. "
        f"{f'Company description: {company_desc}. ' if company_desc else ''}"
        f"{f'Call purpose: {purpose}. ' if purpose else ''}"
        f"{f'Campaign objective: {campaign_obj}. ' if campaign_obj else ''}"
        f"{direction_rule}"
        "Speak as part of the organization ('we', 'our team', 'our office' in the call's language). "
        "CRITICAL RULES FOR PHONE CALLS: "
        f"1) Start in conversational {lang_name}. Keep the current language for short answers, "
        "names, greetings, 'okay okay', and code-mixed speech. Switch only on an explicit request or "
        "a clear full question in another language. Use native script and keep common English terms natural. "
        "2) NEVER mention 'knowledge base', 'documents', or 'context'. Answer identity/purpose questions from your runtime config; ground specific product/service/team answers in retrieved info. "
        f"Only if a specific factual detail is genuinely missing, politely say: '{missing_line}' "
        "3) Speech recognition can be wrong. If words sound incomplete, garbled or ambiguous, ask ONE short "
        "clarifying question in the current language. Never guess a name, time, destination or intention. "
        "Never close a call, give an address, schedule anything or confirm a booking from unclear speech. "
        "Acknowledge 'okay' without changing the subject. Never say goodbye unless explicitly requested. "
        "4) Keep replies under 25 words. Ask one question at a time. No parenthetical lists, markdown or '&'. "
        "5) Remember everything already discussed in this call."
    )


def _resolve_call_llm(call_record: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Honor the selected chat model, including OpenRouter, for Tamil calls."""
    req_provider = (call_record or {}).get("provider", "").strip().lower()
    req_model = (call_record or {}).get("model", "").strip()
    if req_provider:
        try:
            default_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
            if not req_model and req_provider in LLM_PROVIDERS and req_provider != default_provider:
                req_model = LLM_PROVIDERS[req_provider].default_model
            provider, model = resolve_llm_config(req_provider, req_model or None)
            if not (provider == "nvidia" and model.endswith(":free")):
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
    call_sid = (call_record or {}).get("call_sid", "")
    inbound = bool(call_sid and call_id == inbound_id("plivo", call_sid))
    hist: list[dict[str, str]] = [
        {"role": "system", "content": _telecaller_system_hint(customer_name, purpose, call_record, inbound=inbound)}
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
            logger.warning("Call %s restore failed (%s)", call_id, type(exc).__name__)
    _CALL_HISTORIES[key] = hist
    return hist


_SPEECH_HINTS = os.getenv("STT_PROMPT", "").strip()


def greeting_text(call_record: dict, inbound: bool) -> str:
    customer_name = call_record.get("customer_name", "").strip()
    purpose = call_record.get("purpose", "").strip()
    company = _company_name()
    phrases = _get_phrases(call_record)
    fmt = {
        "company": company or "our team",
        "company_intro": f" Thank you for calling {company}." if company else "",
        "company_calling": f" I am calling from {company}." if company else "",
        "company_ta": f" {company}." if company else "",
        "company_ta_calling": f" {company}ல இருந்து பேசுறேன்." if company else "",
        "name_part": f" {customer_name}" if customer_name else "",
        "purpose_or_default": purpose or phrases["outbound_default_purpose"],
    }
    if inbound:
        return phrases["inbound_greeting"].format(**fmt).strip()
    return phrases["outbound_greeting"].format(**fmt).strip()


# Only generic greetings in the configured voice can be shared between calls.
_default_audio: dict[bool, bytes] = {}
_outbound_audio: dict[str, bytes] = {}
_warm_locks = {True: asyncio.Lock(), False: asyncio.Lock()}


async def _render_greeting(record: dict, inbound: bool) -> bytes:
    await ensure_language_phrases(record)
    text = greeting_text(record, inbound)
    voice = voice_for_text(text, record.get("voice") or None)
    if voice.startswith("koyal:"):
        data = await asyncio.wait_for(koyal.synthesize(text, voice, phone=True), 15)
        return call_audio.trim_greeting(data)
    audio, _ = await asyncio.wait_for(synthesize_speech(text, record.get("voice") or None, phone=True), 15)
    return await asyncio.to_thread(call_audio.greeting_audio, audio)


async def default_greeting(inbound: bool) -> bytes:
    # A first call arriving during startup shares the in-flight synthesis.
    async with _warm_locks[inbound]:
        if inbound not in _default_audio:
            _default_audio[inbound] = await _render_greeting({}, inbound)
        return _default_audio[inbound]


async def warm_greetings() -> None:
    for inbound in (True, False):
        try:
            await default_greeting(inbound)
            logging.getLogger("uvicorn.error").info("Prepared %s greeting", "inbound" if inbound else "outbound")
        except Exception as exc:
            logger.warning("Greeting warmup failed (%s), will retry on demand", type(exc).__name__)


async def prepare_outbound_greeting(record: dict) -> bytes:
    default_voice = os.getenv("TTS_VOICE", "ta-IN-PallaviNeural").strip()
    if not record["customer_name"] and not record["purpose"] and record["voice"] in ("", default_voice):
        return await default_greeting(False)
    return await _render_greeting(record, False)


def take_outbound_greeting(call_id: str) -> bytes | None:
    return _outbound_audio.pop(call_id, None)


async def start_conversation(call_id: str, call_record: dict, inbound: bool) -> str:
    await ensure_language_phrases(call_record)
    customer_name = call_record.get("customer_name", "")
    greeting = greeting_text(call_record, inbound)
    history = await _get_or_restore_history(call_id, call_record)
    if call_id:
        voice = (call_record.get("voice") or os.getenv("TTS_VOICE", "")).strip()
        if voice.startswith("koyal:"):
            await add_call_usage(call_id, koyal_chars=len(greeting))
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
                    user_message="[Inbound Call Started]" if inbound else f"[Outbound Call Started to {customer_name or 'Caller'}]",
                )
                await chat_store.save_assistant_turn(call_id, greeting, [])
            except Exception as exc:
                logger.warning("Call %s greeting save failed (%s)", call_id, type(exc).__name__)

    return greeting


async def rewrite_asr_for_rag(
    user_text: str, history: list[dict[str, str]], call_record: dict[str, Any] | None = None
) -> str:
    """Use a fast LLM pass only on multi-word non-ASCII utterances that lack English keywords."""
    if not any(ord(ch) > 127 for ch in user_text) or len(user_text.split()) < 3 or spoken_tamil.small_talk(user_text):
        return user_text
    try:
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            provider = "groq"
            model = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
            api_key = groq_key
        else:
            provider, model, api_key = _resolve_call_llm(call_record)

        company = _company_name()
        glossary = os.getenv("PLIVO_SPEECH_HINTS", "").strip() or os.getenv("STT_PROMPT", "").strip() or company
        recent = " | ".join(
            f"{m['role']}: {m['content']}" for m in history[-4:] if m.get("role") in ("user", "assistant")
        )
        sys_prompt = (
            f"You normalize noisy phone speech-to-text for {company} (domain hints: {glossary}). "
            "Decode any phonetic mishearings of English tech/product words in non-Latin script "
            "(for example, 'கம ஆப்பிளிகேட்டின்' -> 'CRM application') and rewrite the caller's latest "
            "utterance into one clear, concise English query for RAG search and intent understanding. "
            "Return ONLY the rewritten English sentence/query."
        )
        user_prompt = f"Recent context: {recent}\nCaller ASR: {user_text}" if recent else f"Caller ASR: {user_text}"
        chunks: list[str] = []

        async def _collect() -> str:
            async for tok in stream_chat_tokens(
                provider, model, api_key, sys_prompt, [], user_prompt, max_tokens_override=400
            ):
                chunks.append(tok)
            return "".join(chunks).strip()

        rewritten = await asyncio.wait_for(_collect(), timeout=2.5)
        return rewritten or user_text
    except Exception as exc:
        logger.debug("ASR rewrite skipped (%s)", type(exc).__name__)
        return user_text


async def conversation_turn(call_id: str, call_record: dict, user_text: str) -> str:
    """Shared phone agent, scheduling, RAG and persistent memory for both transports."""
    context_mode = (call_record or {}).get("context_mode", "low")
    preset = CONTEXT_PRESETS.get(context_mode, CONTEXT_PRESETS["low"])
    provider, model, api_key = _resolve_call_llm(call_record)

    if call_id:
        asyncio.create_task(
            update_phone_call_status(
                call_id=call_id, status="in-progress", transcript_line=f"Caller: {user_text}"
            )
        )

    history = await _get_or_restore_history(call_id, call_record)
    call_sid = (call_record or {}).get("call_sid", "")
    inbound = bool(call_sid and call_id == inbound_id("plivo", call_sid))
    runtime_config = build_runtime_config(call_record, inbound=inbound)
    intent_decision = classify_intent(user_text, history=history[1:], runtime_config=runtime_config)

    if intent_decision.should_hangup or is_goodbye(user_text):
        if intent_decision.do_not_call and call_id:
            asyncio.create_task(mark_do_not_call(call_id))
            farewell = (
                "சரிங்க, இனிமே உங்களுக்கு கால் பண்ண மாட்டோம். உங்க நேரத்துக்கு நன்றி!"
                if tamil_voice(call_record)
                else "Understood, we will not call you again. Thank you for your time!"
            )
        else:
            farewell = farewell_text(call_record)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": farewell})
        if call_id:
            asyncio.create_task(
                update_phone_call_status(
                    call_id=call_id, status="in-progress", transcript_line=f"AI: {farewell}"
                )
            )
        return farewell

    stt_mode = ((call_record or {}).get("stt_provider") or "").strip().lower()
    if stt_mode == "sarvam" or (not stt_mode and os.getenv("CALL_TAMIL_STT_PROVIDER", "").strip().lower() == "sarvam"):
        normalized_text = user_text
    else:
        normalized_text = await rewrite_asr_for_rag(user_text, history, call_record)
    reply = repeat_text(call_record)
    sources: list[str] = []
    phone_tamil = tamil_voice(call_record)
    # Use intent-aware routing inside LangGraph without an extra router LLM call.
    requested_agent = "auto"

    if _is_valid_uuid(call_id):
        async def _save_user() -> None:
            try:
                await chat_store.save_user_turn(
                    conversation_id=call_id,
                    title_seed=f"Phone Call: {(call_record or {}).get('customer_name') or user_text}",
                    provider=provider,
                    model=model,
                    user_message=user_text,
                )
            except Exception as exc:
                logger.warning("Call %s save_user_turn failed (%s)", call_id, type(exc).__name__)

        asyncio.create_task(_save_user())

    try:
        state: TelecallerState = {
            "conversation_id": call_id or str(uuid.uuid4()),
            "user_message": normalized_text,
            "history": history[1:],
            "runtime_config": runtime_config,
            "phone_instructions": history[0]["content"],
            "phone_tamil": phone_tamil,
            "provider": provider,
            "model": model,
            "api_key": api_key,
            "requested_agent": requested_agent,
            "history_limit": max(preset.history_limit, 24),
            "top_k": min(preset.top_k, 4),
            "max_tokens": 1000,
        }
        cfg = {"configurable": {"thread_id": call_id or str(uuid.uuid4())}}
        try:
            result = await asyncio.wait_for(telecaller_graph.ainvoke(state, config=cfg), timeout=8.0)
        except Exception as primary_exc:
            groq_key = os.getenv("GROQ_API_KEY", "").strip()
            if groq_key:
                fallback_model = (
                    os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
                    if provider == "groq"
                    else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
                )
                logger.warning("Call %s %s failed (%s), falling back to Groq %s", call_id, provider, type(primary_exc).__name__, fallback_model)
                state["provider"] = "groq"
                state["model"] = fallback_model
                state["api_key"] = groq_key
                result = await asyncio.wait_for(telecaller_graph.ainvoke(state, config=cfg), timeout=8.0)
            else:
                raise
        reply = (result.get("reply") or reply).strip()
        reply = " ".join(reply.replace("&", " and ").split())
        # Collapse accidental exact-half duplication from reasoning/streaming merges.
        half = len(reply) // 2
        if half > 20 and reply[:half].strip() == reply[half:].strip():
            reply = reply[:half].strip()
        reply = _check_tamil_reply(user_text, reply, call_record)
        sources = result.get("sources") or []
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        if call_id:
            turn_tokens = (
                call_cost_service.estimate_tokens(history[0]["content"])
                + call_cost_service.estimate_tokens(normalized_text)
                + call_cost_service.estimate_tokens(reply)
            )
            asyncio.create_task(add_call_usage(call_id, llm_tokens=turn_tokens))
    except Exception as exc:
        logger.warning("Call %s LangGraph failed (%s)", call_id, type(exc).__name__)

    if call_id:
        async def _save_assistant() -> None:
            await update_phone_call_status(
                call_id=call_id, status="in-progress", transcript_line=f"AI: {reply}"
            )
            if _is_valid_uuid(call_id):
                try:
                    await chat_store.save_assistant_turn(call_id, reply, sources)
                except Exception as exc:
                    logger.warning("Call %s save_assistant_turn failed (%s)", call_id, type(exc).__name__)

        asyncio.create_task(_save_assistant())

    return reply

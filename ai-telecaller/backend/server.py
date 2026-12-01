import asyncio
import io
import json
import os
import tempfile
import uuid
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anthropic
import av
import numpy as np
import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import types as genai_types
from langchain_postgres import PGVector
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from ingest import COLLECTION_NAME, get_embeddings, ingest_file

load_dotenv(override=True)

ALLOWED_EXTENSIONS = {".txt", ".pdf"}

SYSTEM_PROMPT = (
    "You are a helpful, professional AI assistant. "
    "Prioritize the provided Knowledge Base Context when answering questions about the company, its services, products, or documents. "
    "If the user asks a general question not covered by the Knowledge Base Context, answer helpfully and concisely while briefly noting it is outside the uploaded documents. "
    "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
)


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration metadata for an LLM provider."""

    label: str
    kind: str  # "openai_compat" | "anthropic" | "google"
    env_key: str | None
    default_model: str
    models: tuple[str, ...]
    base_url: str | None = None
    base_url_env: str | None = None


LLM_PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        label="OpenAI",
        kind="openai_compat",
        env_key="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"),
    ),
    "anthropic": ProviderSpec(
        label="Anthropic (Claude)",
        kind="anthropic",
        env_key="ANTHROPIC_API_KEY",
        default_model="claude-3-5-haiku-latest",
        models=("claude-3-5-haiku-latest", "claude-sonnet-4-20250514"),
    ),
    "google": ProviderSpec(
        label="Google (Gemini)",
        kind="google",
        env_key="GOOGLE_API_KEY",
        default_model="gemini-2.5-flash",
        models=("gemini-2.5-flash", "gemini-2.5-pro"),
    ),
    "groq": ProviderSpec(
        label="Groq",
        kind="openai_compat",
        env_key="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
        models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
        base_url="https://api.groq.com/openai/v1",
    ),
    "openrouter": ProviderSpec(
        label="OpenRouter",
        kind="openai_compat",
        env_key="OPENROUTER_API_KEY",
        default_model="nvidia/nemotron-3.5-lightning:free",
        models=(
            "nvidia/nemotron-3.5-lightning:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "openai/gpt-4o-mini",
        ),
        base_url="https://openrouter.ai/api/v1",
    ),
    "ollama": ProviderSpec(
        label="Ollama (Local)",
        kind="openai_compat",
        env_key=None,
        default_model="llama3.2",
        models=("llama3.2", "qwen2.5:7b", "mistral"),
        base_url="http://host.docker.internal:11434/v1",
        base_url_env="OLLAMA_BASE_URL",
    ),
}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    context_mode: Literal["low", "high"] | None = None
    conversation_id: str | None = None


@dataclass(frozen=True)
class ContextPreset:
    history_limit: int
    top_k: int
    max_tokens: int


CONTEXT_PRESETS: dict[str, ContextPreset] = {
    "low": ContextPreset(history_limit=4, top_k=3, max_tokens=1536),
    "high": ContextPreset(history_limit=16, top_k=10, max_tokens=4096),
}


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str | None = None


VOICE_OPTIONS: list[dict[str, str]] = [
    {"id": "en-IN-NeerjaNeural", "label": "Indian English · Neerja (Female)"},
    {"id": "en-IN-PrabhatNeural", "label": "Indian English · Prabhat (Male)"},
    {"id": "ta-IN-PallaviNeural", "label": "Tamil · Pallavi (Female)"},
    {"id": "ta-IN-ValluvarNeural", "label": "Tamil · Valluvar (Male)"},
    {"id": "piper:ta_IN-google-medium", "label": "Tamil · Piper (Open-Source)"},
    {"id": "piper:en_US-lessac-medium", "label": "US English · Piper (Open-Source)"},
]


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


_vector_store: PGVector | None = None
_whisper_model: Any = None
_piper_voices: dict[str, Any] = {}


def resolve_llm_config(provider_arg: str | None = None, model_arg: str | None = None) -> tuple[str, str]:
    """Resolve the LLM provider and model from request params or env defaults."""
    provider = (provider_arg or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
    if provider not in LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Choose from: {', '.join(LLM_PROVIDERS)}."
        )
    spec = LLM_PROVIDERS[provider]
    model = (model_arg or os.getenv("LLM_MODEL") or spec.default_model).strip()
    if not model:
        model = spec.default_model
    return provider, model


def validate_provider_key(provider: str) -> str:
    """Return the API key for a provider or raise ValueError if missing."""
    spec = LLM_PROVIDERS[provider]
    if not spec.env_key:
        return ""
    api_key = os.getenv(spec.env_key, "").strip()
    if not api_key:
        raise ValueError(f"{spec.env_key} is not set for provider '{provider}'.")
    return api_key


def get_vector_store() -> PGVector:
    """Lazily initialize the async PGVector store."""
    global _vector_store
    if _vector_store is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
        _vector_store = PGVector(
            embeddings=get_embeddings(),
            collection_name=COLLECTION_NAME,
            connection=database_url,
            async_mode=True,
        )
    return _vector_store


def get_rag_top_k() -> int:
    """Return the configured number of RAG chunks to retrieve from pgvector."""
    raw = os.getenv("RAG_TOP_K", "8").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"RAG_TOP_K must be an integer, got '{raw}'.") from exc
    return max(1, value)


def get_llm_params() -> tuple[float, int]:
    """Return (temperature, max_tokens) from env with safe defaults."""
    raw_temp = os.getenv("LLM_TEMPERATURE", "0.3").strip()
    raw_tokens = os.getenv("LLM_MAX_TOKENS", "1024").strip()
    try:
        temperature = max(0.0, min(2.0, float(raw_temp)))
        max_tokens = max(64, int(raw_tokens))
    except ValueError as exc:
        raise ValueError("LLM_TEMPERATURE must be a float and LLM_MAX_TOKENS an integer.") from exc
    return temperature, max_tokens


async def lookup_knowledge_base(query: str, k: int | None = None) -> list[str]:
    """Search the company knowledge base for the top matching chunks."""
    top_k = k if k is not None else get_rag_top_k()
    vector_store = get_vector_store()
    docs = await vector_store.asimilarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]


async def stream_chat_tokens(
    provider: str,
    model: str,
    api_key: str,
    system_prompt: str,
    history: list[ChatMessage],
    user_message: str,
    history_limit: int = 10,
    max_tokens_override: int | None = None,
) -> AsyncIterator[str]:
    """Yield text tokens incrementally from the selected LLM provider."""
    spec = LLM_PROVIDERS[provider]
    temperature, env_max_tokens = get_llm_params()
    max_tokens = max_tokens_override if max_tokens_override is not None else env_max_tokens
    clean_history = [
        {"role": m.role, "content": m.content}
        for m in history[-history_limit:]
        if m.role in {"user", "assistant"} and m.content.strip()
    ]

    if spec.kind == "openai_compat":
        base_url = (
            os.getenv(spec.base_url_env, spec.base_url or "")
            if spec.base_url_env
            else spec.base_url
        )
        client = AsyncOpenAI(
            api_key=api_key or "ollama",
            base_url=base_url,
        )
        messages: list[Any] = [
            {"role": "system", "content": system_prompt},
            *clean_history,
            {"role": "user", "content": user_message},
        ]
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if provider == "openrouter":
            create_kwargs["extra_body"] = {"reasoning": {"effort": "none"}}

        stream = await client.chat.completions.create(**create_kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
        return

    if spec.kind == "anthropic":
        client = anthropic.AsyncAnthropic(api_key=api_key)
        messages = [*clean_history, {"role": "user", "content": user_message}]
        async with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=messages,  # type: ignore[arg-type]
        ) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text
        return

    if spec.kind == "google":
        client = genai.Client(api_key=api_key)
        contents = [
            *[
                genai_types.Content(
                    role="model" if m["role"] == "assistant" else "user",
                    parts=[genai_types.Part.from_text(text=m["content"])],
                )
                for m in clean_history
            ],
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=user_message)],
            ),
        ]
        stream = await client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
        return

    raise ValueError(f"Unsupported provider kind: {spec.kind}")


def sse_event(payload: dict[str, Any]) -> str:
    """Format a JSON payload as a Server-Sent Event frame."""
    return f"data: {json.dumps(payload)}\n\n"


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
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm16 = np.concatenate(chunks)
    return pcm16.astype(np.float32) / 32768.0


def transcribe_audio_file(audio_path: str) -> str:
    """Transcribe an audio file synchronously using local faster-whisper."""
    model = get_whisper_model()
    audio = decode_audio_to_16k_mono(audio_path)
    if audio.size == 0:
        return ""
    prompt = os.getenv("STT_PROMPT", "").strip() or None
    segments, _ = model.transcribe(audio, vad_filter=True, initial_prompt=prompt)
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


async def transcribe_with_groq(audio_bytes: bytes, filename: str) -> str:
    """Transcribe audio using Groq's fast whisper-large-v3-turbo endpoint."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    client = AsyncOpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
    stt_model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip() or "whisper-large-v3-turbo"
    prompt = os.getenv("STT_PROMPT", "").strip() or None
    file_tuple = (filename, audio_bytes, "audio/webm")
    kwargs: dict[str, Any] = {"model": stt_model, "file": file_tuple}
    if prompt:
        kwargs["prompt"] = prompt
    result = await client.audio.transcriptions.create(**kwargs)
    return (result.text or "").strip()


def synthesize_speech_wav(text: str, voice_name: str) -> bytes:
    """Synthesize speech to WAV bytes using Piper TTS."""
    voice = get_piper_voice(voice_name)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue()


async def synthesize_edge_tts_mp3(text: str, voice_name: str) -> bytes:
    """Synthesize natural neural speech (Indian English, Tamil, etc.) using edge-tts."""
    import edge_tts

    communicate = edge_tts.Communicate(text, voice_name)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _pg_conninfo() -> str:
    """Convert SQLAlchemy DATABASE_URL to a standard psycopg connection string."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def ensure_chat_tables() -> None:
    """Create conversation persistence tables if they do not exist."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    id UUID PRIMARY KEY,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id UUID NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_id
                    ON chat_messages(conversation_id, id);
                """
            )
        await conn.commit()


async def save_conversation_turn(
    conversation_id: str | None,
    title_seed: str,
    provider: str,
    model: str,
    user_message: str,
) -> str:
    """Ensure a conversation row exists and store the incoming user message."""
    conv_id = conversation_id or str(uuid.uuid4())
    try:
        uuid.UUID(conv_id)
    except ValueError:
        conv_id = str(uuid.uuid4())

    title = title_seed.strip().replace("\n", " ")[:60] or "New Conversation"
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO chat_conversations (id, title, provider, model)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET provider = EXCLUDED.provider,
                    model = EXCLUDED.model,
                    updated_at = NOW();
                """,
                (conv_id, title, provider, model),
            )
            await cur.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, sources)
                VALUES (%s, 'user', %s, '[]'::jsonb);
                """,
                (conv_id, user_message),
            )
        await conn.commit()
    return conv_id


async def save_assistant_message(
    conversation_id: str,
    content: str,
    sources: list[str],
) -> None:
    """Persist the completed assistant reply and retrieved RAG sources."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, sources)
                VALUES (%s, 'assistant', %s, %s::jsonb);
                """,
                (conversation_id, content, json.dumps(sources)),
            )
            await cur.execute(
                "UPDATE chat_conversations SET updated_at = NOW() WHERE id = %s;",
                (conversation_id,),
            )
        await conn.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize chat persistence tables on startup."""
    await ensure_chat_tables()
    yield


app = FastAPI(title="AI Telecaller Chat API", lifespan=lifespan)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/models")
async def list_models():
    """Return supported LLM providers, suggested models, and configuration status."""
    default_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if default_provider not in LLM_PROVIDERS:
        default_provider = "openai"
    default_model = os.getenv("LLM_MODEL") or LLM_PROVIDERS[default_provider].default_model

    return {
        "default_provider": default_provider,
        "default_model": default_model,
        "providers": [
            {
                "id": pid,
                "label": spec.label,
                "default_model": spec.default_model,
                "models": list(spec.models),
                "configured": True if spec.env_key is None else bool(os.getenv(spec.env_key, "").strip()),
            }
            for pid, spec in LLM_PROVIDERS.items()
        ],
    }


@app.post("/api/upload")
async def upload_knowledge_base(file: UploadFile = File(...)):
    """Upload a .txt or .pdf document and ingest it into pgvector."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Upload a .txt or .pdf file.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        chunks = await asyncio.to_thread(ingest_file, tmp_path)
        global _vector_store
        _vector_store = None
        return {
            "status": "ok",
            "filename": file.filename,
            "chunks": chunks,
            "collection": COLLECTION_NAME,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Stream an assistant reply via SSE using RAG context from pgvector."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        provider, model = resolve_llm_config(request.provider, request.model)
        api_key = validate_provider_key(provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    preset = CONTEXT_PRESETS.get(request.context_mode) if request.context_mode else None
    top_k = preset.top_k if preset else None
    history_limit = preset.history_limit if preset else 10
    max_tokens_override = preset.max_tokens if preset else None

    last_user_msg = next(
        (m.content.strip() for m in reversed(request.history) if m.role == "user" and m.content.strip()),
        "",
    )
    search_query = f"{last_user_msg}\n{message}" if last_user_msg and len(message) < 80 else message

    try:
        sources = await lookup_knowledge_base(search_query, k=top_k)
    except Exception as exc:
        print(f"[RAG] lookup_knowledge_base failed: {exc}", flush=True)
        sources = []

    context_block = (
        "\n\n---\n\n".join(sources)
        if sources
        else "No documents are currently indexed in the knowledge base."
    )
    augmented_system_prompt = f"{SYSTEM_PROMPT}\n\nKnowledge Base Context:\n{context_block}"

    try:
        conv_id = await save_conversation_turn(
            conversation_id=request.conversation_id,
            title_seed=message,
            provider=provider,
            model=model,
            user_message=message,
        )
    except Exception as exc:
        print(f"[DB] save_conversation_turn failed: {exc}", flush=True)
        conv_id = request.conversation_id or str(uuid.uuid4())

    async def event_stream() -> AsyncIterator[str]:
        yield sse_event(
            {
                "type": "sources",
                "conversation_id": conv_id,
                "sources": sources,
                "provider": provider,
                "model": model,
            }
        )
        full_reply_parts: list[str] = []
        try:
            async for token in stream_chat_tokens(
                provider=provider,
                model=model,
                api_key=api_key,
                system_prompt=augmented_system_prompt,
                history=request.history,
                user_message=message,
                history_limit=history_limit,
                max_tokens_override=max_tokens_override,
            ):
                clean_token = token.replace("*", "")
                if clean_token:
                    full_reply_parts.append(clean_token)
                    yield sse_event({"type": "token", "token": clean_token})
            full_reply = "".join(full_reply_parts).strip()
            if not full_reply:
                yield sse_event(
                    {
                        "type": "error",
                        "detail": "The model returned an empty response. Please try again or switch models.",
                    }
                )
                return
            try:
                await save_assistant_message(conv_id, full_reply, sources)
            except Exception as exc:
                print(f"[DB] save_assistant_message failed: {exc}", flush=True)
            yield sse_event({"type": "done", "conversation_id": conv_id})
        except Exception as exc:
            yield sse_event({"type": "error", "detail": f"Chat failed: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/conversations")
async def list_conversations():
    """List saved conversations ordered by most recently updated."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id::text, title, provider, model, updated_at
                FROM chat_conversations
                ORDER BY updated_at DESC
                LIMIT 30;
                """
            )
            rows = await cur.fetchall()
    return {
        "conversations": [
            {
                "id": row[0],
                "title": row[1],
                "provider": row[2],
                "model": row[3],
                "updated_at": row[4].isoformat(),
            }
            for row in rows
        ]
    }


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Fetch a saved conversation and all of its messages."""
    try:
        uuid.UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id::text, title, provider, model, updated_at
                FROM chat_conversations
                WHERE id = %s;
                """,
                (conversation_id,),
            )
            conv = await cur.fetchone()
            if not conv:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            await cur.execute(
                """
                SELECT role, content, sources
                FROM chat_messages
                WHERE conversation_id = %s
                ORDER BY id ASC;
                """,
                (conversation_id,),
            )
            msgs = await cur.fetchall()

    return {
        "id": conv[0],
        "title": conv[1],
        "provider": conv[2],
        "model": conv[3],
        "updated_at": conv[4].isoformat(),
        "messages": [
            {
                "role": m[0],
                "content": m[1],
                "sources": m[2] if isinstance(m[2], list) else [],
            }
            for m in msgs
        ],
    }


@app.patch("/api/conversations/{conversation_id}")
async def rename_conversation(conversation_id: str, request: RenameConversationRequest):
    """Rename a saved conversation."""
    try:
        uuid.UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc

    new_title = request.title.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE chat_conversations
                SET title = %s
                WHERE id = %s
                RETURNING id;
                """,
                (new_title, conversation_id),
            )
            updated = await cur.fetchone()
        await conn.commit()

    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "renamed", "id": conversation_id, "title": new_title}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a saved conversation and its messages."""
    try:
        uuid.UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM chat_conversations WHERE id = %s RETURNING id;",
                (conversation_id,),
            )
            deleted = await cur.fetchone()
        await conn.commit()

    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted", "id": conversation_id}


@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    """Transcribe recorded browser audio via Groq Whisper Large v3 Turbo or local faster-whisper."""
    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    filename = audio.filename or "recording.webm"
    stt_provider = os.getenv("STT_PROVIDER", "auto").strip().lower()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if stt_provider == "groq" or (stt_provider == "auto" and groq_key):
        try:
            text = await transcribe_with_groq(content, filename)
            return {"text": text, "provider": "groq"}
        except Exception as exc:
            if stt_provider == "groq":
                raise HTTPException(status_code=500, detail=f"Groq STT failed: {exc}") from exc
            print(f"[STT] Groq failed, falling back to local faster-whisper: {exc}", flush=True)

    suffix = Path(filename).suffix or ".webm"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        text = await asyncio.to_thread(transcribe_audio_file, str(tmp_path))
        return {"text": text, "provider": "local"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/api/voices")
async def list_voices():
    """Return available TTS voices (Indian English, Tamil, and Piper open-source)."""
    default_voice = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural").strip() or "en-IN-NeerjaNeural"
    return {"default_voice": default_voice, "voices": VOICE_OPTIONS}


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    """Synthesize spoken audio using edge-tts (Indian/Tamil) or local Piper TTS."""
    clean_text = request.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    voice = (request.voice or os.getenv("TTS_VOICE", "en-IN-NeerjaNeural")).strip()
    try:
        if voice.startswith("piper:") or "Neural" not in voice:
            piper_name = voice.removeprefix("piper:")
            wav_bytes = await asyncio.to_thread(synthesize_speech_wav, clean_text, piper_name)
            return Response(content=wav_bytes, media_type="audio/wav")

        mp3_bytes = await synthesize_edge_tts_mp3(clean_text, voice)
        return Response(content=mp3_bytes, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc

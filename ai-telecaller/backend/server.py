import asyncio
import csv
import io
import json
import logging
import os
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents import AGENTS, route_to_agent
from graph.state import TelecallerState
from graph.workflow import telecaller_graph
from services import appointment_store, call_service, call_stream, chat_store, indic_tamil, koyal, plivo_usage, plivo_voice_service, telephony
from services.llm_service import (
    CONTEXT_PRESETS,
    get_models_summary,
    resolve_llm_config,
    validate_provider_key,
)
from services.mail_service import send_email_smtp
from services.rag_service import COLLECTION_NAME, clear_knowledge_base, get_embeddings, get_knowledge_stats, ingest_file
from services.voice_service import STT_OPTIONS, VOICE_OPTIONS, default_stt_provider, synthesize_speech, transcribe_audio

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".txt", ".pdf"}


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
    agent: str | None = "auto"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str | None = None


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class SendMailRequest(BaseModel):
    to: str = Field(..., min_length=3)
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    approved: bool = True
    thread_id: str | None = None


class CreateAppointmentRequest(BaseModel):
    customer_name: str = Field(..., min_length=1, max_length=120)
    contact: str = Field(..., min_length=2, max_length=160)
    preferred_time: str = ""
    topic: str = ""
    conversation_id: str | None = None
    source_message: str = ""


class UpdateAppointmentStatusRequest(BaseModel):
    status: Literal["pending", "confirmed", "completed", "cancelled"]


class OutboundCallRequest(BaseModel):
    to_number: str = Field(..., min_length=8, max_length=32)
    customer_name: str = ""
    purpose: str = ""
    provider: str | None = None
    model: str | None = None
    context_mode: Literal["low", "high"] = "low"
    voice: str | None = None
    stt_provider: str | None = None


def sse_event(payload: dict[str, Any]) -> str:
    """Format a JSON payload as a Server-Sent Event frame."""
    return f"data: {json.dumps(payload)}\n\n"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize chat, appointment, and phone call tables on startup."""
    await chat_store.ensure_chat_tables()
    await appointment_store.ensure_appointment_table()
    await call_service.ensure_phone_calls_table()
    if os.getenv("CALL_TAMIL_STT_PROVIDER", "").strip().lower() == "indicconformer":
        await asyncio.to_thread(indic_tamil.load)
        logger.info("Tamil phone recognition ready: IndicConformer (local CPU)")
    # Pre-warm embeddings model in background to reduce first-turn latency
    asyncio.create_task(asyncio.to_thread(get_embeddings))
    carrier, _ = telephony.configuration()
    warmup = None
    if carrier and os.getenv("PLIVO_STT", "false").strip().lower() != "true":
        warmup = asyncio.create_task(call_service.warm_greetings())
    try:
        yield
    finally:
        if warmup:
            warmup.cancel()
            await asyncio.gather(warmup, return_exceptions=True)


app = FastAPI(title="AI Knowledge Studio API", lifespan=lifespan)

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


@app.get("/api/agents")
async def list_agents():
    """Return available specialist agents for multi-agent routing."""
    return {
        "default_agent": "auto",
        "agents": [
            {
                "id": "auto",
                "label": "Auto (Multi-Agent Router)",
                "description": "Automatically routes each message to the right specialist.",
            },
            *[{"id": a.id, "label": a.label, "description": a.description} for a in AGENTS.values()],
        ],
    }


@app.get("/api/models")
async def list_models():
    """Return supported LLM providers, suggested models, and configuration status."""
    return get_models_summary()


@app.get("/api/voices")
async def list_voices():
    """Return the configured voice and available Koyal, Edge and Piper options."""
    default_voice = os.getenv("TTS_VOICE", "ta-IN-PallaviNeural").strip() or "ta-IN-PallaviNeural"
    return {
        "default_voice": default_voice,
        "voices": VOICE_OPTIONS,
        "default_stt": default_stt_provider(),
        "stt_options": STT_OPTIONS,
    }


@app.get("/api/knowledge")
async def knowledge_status():
    """Return current pgvector knowledge base chunk count and sources."""
    return await get_knowledge_stats()


@app.delete("/api/knowledge")
async def delete_knowledge_base():
    """Delete all indexed RAG chunks from pgvector."""
    deleted = await clear_knowledge_base()
    return {"status": "deleted", "deleted_chunks": deleted}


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
    """Stream an assistant reply via SSE using the LangGraph multi-agent workflow."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        provider, model = resolve_llm_config(request.provider, request.model)
        api_key = validate_provider_key(provider)
        route_to_agent(message, request.agent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    preset = CONTEXT_PRESETS.get(request.context_mode) if request.context_mode else None
    top_k = preset.top_k if preset else None
    history_limit = preset.history_limit if preset else 10
    max_tokens_override = preset.max_tokens if preset else None

    try:
        conv_id = await chat_store.save_user_turn(
            conversation_id=request.conversation_id,
            title_seed=message,
            provider=provider,
            model=model,
            user_message=message,
        )
    except Exception as exc:
        print(f"[DB] save_user_turn failed: {exc}", flush=True)
        conv_id = request.conversation_id or str(uuid.uuid4())

    thread_id = f"{conv_id}:{uuid.uuid4().hex[:8]}"
    initial_state: TelecallerState = {
        "conversation_id": conv_id,
        "user_message": message,
        "history": [{"role": m.role, "content": m.content} for m in request.history],
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "requested_agent": request.agent or "auto",
        "history_limit": history_limit,
        "top_k": top_k,
        "max_tokens": max_tokens_override,
    }
    graph_config = {"configurable": {"thread_id": thread_id}}

    async def event_stream() -> AsyncIterator[str]:
        sources: list[str] = []
        selected_agent = "rag_researcher"
        agent_label = AGENTS["rag_researcher"].label
        full_reply_parts: list[str] = []
        sources_emitted = False
        trace_nodes: list[str] = []
        interrupted_for_mail = False
        saved_appointment: dict[str, Any] | None = None
        admin_report_data: dict[str, Any] | None = None

        try:
            async for mode, chunk in telecaller_graph.astream(
                initial_state,
                config=graph_config,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    if chunk.get("type") == "token":
                        token = chunk.get("token", "")
                        if token:
                            full_reply_parts.append(token)
                            yield sse_event({"type": "token", "token": token})
                elif mode == "updates" and isinstance(chunk, dict):
                    if "router" in chunk:
                        trace_nodes.append("router")
                        router_out = chunk["router"]
                        selected_agent = router_out.get("selected_agent", selected_agent)
                        agent_label = router_out.get("agent_label", agent_label)
                        if not router_out.get("use_rag", True) and not sources_emitted:
                            sources_emitted = True
                            yield sse_event(
                                {
                                    "type": "sources",
                                    "conversation_id": conv_id,
                                    "sources": sources,
                                    "provider": provider,
                                    "model": model,
                                    "agent": selected_agent,
                                    "agent_label": agent_label,
                                }
                            )
                    if "retrieve_context" in chunk:
                        trace_nodes.append("retrieve_context")
                        sources = chunk["retrieve_context"].get("sources", [])
                        if not sources_emitted:
                            sources_emitted = True
                            yield sse_event(
                                {
                                    "type": "sources",
                                    "conversation_id": conv_id,
                                    "sources": sources,
                                    "provider": provider,
                                    "model": model,
                                    "agent": selected_agent,
                                    "agent_label": agent_label,
                                }
                            )
                    for specialist_node in ("general_assistant", "rag_researcher", "support_scheduler"):
                        if specialist_node in chunk:
                            trace_nodes.append(specialist_node)
                    if "support_scheduler" in chunk:
                        appt = chunk["support_scheduler"].get("appointment")
                        if appt:
                            saved_appointment = appt
                            yield sse_event({"type": "appointment_saved", "appointment": appt})
                        report_payload = chunk["support_scheduler"].get("admin_report")
                        if report_payload:
                            admin_report_data = report_payload
                    if "__interrupt__" in chunk:
                        interrupted_for_mail = True
                        trace_nodes.extend(["mail_agent.draft", "human_approval"])
                        interrupts = chunk["__interrupt__"]
                        if interrupts:
                            intr = interrupts[0]
                            val = getattr(intr, "value", intr)
                            if isinstance(val, dict) and val.get("type") == "email_approval":
                                yield sse_event(
                                    {
                                        "type": "email_draft",
                                        "draft": val.get("draft"),
                                        "clean_reply": val.get("clean_reply") or "".join(full_reply_parts).strip(),
                                        "thread_id": thread_id,
                                    }
                                )

            full_reply = "".join(full_reply_parts).strip()
            if not full_reply:
                yield sse_event(
                    {
                        "type": "error",
                        "detail": "The model returned an empty response. Please try again or switch models.",
                    }
                )
                return

            if trace_nodes:
                yield sse_event({"type": "graph_trace", "nodes": trace_nodes})

            if not interrupted_for_mail:
                if selected_agent == "support_scheduler" and admin_report_data:
                    yield sse_event(
                        {
                            "type": "ui_block",
                            "component": "admin_report",
                            "data": admin_report_data,
                        }
                    )
                elif selected_agent == "support_scheduler" and not saved_appointment:
                    yield sse_event(
                        {
                            "type": "ui_block",
                            "component": "booking_card",
                            "data": {"title": "Quick Demo & Callback Form", "defaultTopic": message[:80]},
                        }
                    )
                elif selected_agent == "rag_researcher" and sources:
                    yield sse_event(
                        {
                            "type": "ui_block",
                            "component": "knowledge_actions",
                            "data": {"sourcesCount": len(sources)},
                        }
                    )

            try:
                await chat_store.save_assistant_turn(conv_id, full_reply, sources)
            except Exception as exc:
                print(f"[DB] save_assistant_turn failed: {exc}", flush=True)
            yield sse_event({"type": "done", "conversation_id": conv_id})
        except Exception as exc:
            yield sse_event({"type": "error", "detail": f"Chat failed: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/appointments")
async def get_appointments(status: str | None = None):
    """Return appointment summary counts and list for the Admin Report."""
    if status and status not in appointment_store.VALID_APPOINTMENT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid status filter.")
    summary, items = await asyncio.gather(
        appointment_store.get_appointment_summary(),
        appointment_store.list_appointments(status),
    )
    return {"summary": summary, "appointments": items}


@app.post("/api/appointments")
async def create_appointment_endpoint(request: CreateAppointmentRequest):
    """Store a new appointment from the Generative UI booking form."""
    appt = await appointment_store.create_appointment(
        customer_name=request.customer_name,
        contact=request.contact,
        preferred_time=request.preferred_time,
        topic=request.topic,
        conversation_id=request.conversation_id,
        source_message=request.source_message,
    )
    return {"status": "created", "appointment": appt}


@app.patch("/api/appointments/{appointment_id}")
async def update_appointment_endpoint(appointment_id: str, request: UpdateAppointmentStatusRequest):
    """Update an appointment's workflow status from the Admin Report."""
    try:
        updated = await appointment_store.update_appointment_status(appointment_id, request.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Appointment not found.")
    return {"status": "updated", "id": appointment_id, "appointment_status": request.status}


@app.get("/api/appointments/export")
async def export_appointments_csv(status: str | None = None):
    """Export all appointments as a downloadable CSV report for admins."""
    items = await appointment_store.list_appointments(status)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Created At", "Customer Name", "Contact", "Preferred Time", "Topic", "Status"])
    for item in items:
        writer.writerow([
            item["id"],
            item["created_at"],
            item["customer_name"],
            item["contact"],
            item["preferred_time"],
            item["topic"],
            item["status"],
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="appointments_report.csv"'},
    )


@app.get("/api/conversations")
async def list_conversations():
    """List saved conversations ordered by most recently updated."""
    return {"conversations": await chat_store.list_conversations()}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Fetch a saved conversation and all of its messages."""
    try:
        conv = await chat_store.get_conversation(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@app.patch("/api/conversations/{conversation_id}")
async def rename_conversation(conversation_id: str, request: RenameConversationRequest):
    """Rename a saved conversation."""
    new_title = request.title.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    try:
        updated = await chat_store.rename_conversation(conversation_id, new_title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "renamed", "id": conversation_id, "title": new_title}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a saved conversation and its messages."""
    try:
        deleted = await chat_store.delete_conversation(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted", "id": conversation_id}


@app.post("/api/mail/send")
async def approve_and_send_mail(request: SendMailRequest):
    """Resume the LangGraph HITL mail subgraph (or fallback to SMTP) after human decision."""
    try:
        if request.thread_id:
            config = {"configurable": {"thread_id": request.thread_id}}
            snapshot = await telecaller_graph.aget_state(config)
            if snapshot and (snapshot.next or snapshot.tasks):
                result = await telecaller_graph.ainvoke(
                    Command(
                        resume={
                            "approved": request.approved,
                            "to": request.to,
                            "subject": request.subject,
                            "body": request.body,
                        }
                    ),
                    config=config,
                )
                return {
                    "status": result.get("approval_status", "sent" if request.approved else "rejected"),
                    "to": request.to.strip(),
                    "thread_id": request.thread_id,
                }

        if not request.approved:
            return {"status": "rejected", "to": request.to.strip()}

        await asyncio.to_thread(send_email_smtp, request.to, request.subject, request.body)
        return {"status": "sent", "to": request.to.strip()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mail send failed: {exc}") from exc


@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    """Transcribe recorded browser audio via Groq Whisper Large v3 Turbo or local faster-whisper."""
    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    try:
        text, provider = await transcribe_audio(content, audio.filename or "recording.webm")
        return {"text": text, "provider": provider}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}") from exc


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    """Return browser audio for the selected speech provider."""
    clean_text = request.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        audio_bytes, media_type = await synthesize_speech(clean_text, request.voice)
        return Response(content=audio_bytes, media_type=media_type)
    except koyal.KoyalError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc


@app.get("/api/plivo/usage")
async def plivo_usage_report(start: date, end: date, request: Request, response: Response):
    """Inclusive calendar days in Plivo's UTC reporting window."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Open this report in the Call Center.")
    if end < start or (end - start).days >= 92 or end > datetime.now(timezone.utc).date():
        raise HTTPException(400, "Choose 1 to 92 days ending no later than today (UTC).")
    response.headers["Cache-Control"] = "no-store"
    try:
        async with asyncio.timeout(25):
            return await plivo_usage.report(start, end)
    except plivo_usage.UsageError as exc:
        raise HTTPException(502, str(exc)) from None
    except TimeoutError:
        raise HTTPException(504, "Plivo took too long. Retry with a shorter date range.") from None


@app.get("/api/calls")
async def list_calls():
    """Return public settings and recent calls."""
    _, config = telephony.configuration()
    return {
        "telephony": config,
        "calls": await call_service.list_phone_calls(),
    }


@app.post("/api/calls/outbound")
async def start_outbound_call(request: OutboundCallRequest):
    """Initiate a real outbound phone call via the selected carrier."""
    try:
        call_row = await call_service.create_outbound_call(
            to_number=request.to_number,
            customer_name=request.customer_name,
            purpose=request.purpose,
            provider=request.provider,
            model=request.model,
            context_mode=request.context_mode,
            voice=request.voice,
            stt_provider=request.stt_provider,
        )
        return {"status": "initiated", "call": call_row}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Outbound call failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Call request failed. Check carrier logs before retrying.") from None


@app.post("/api/calls/{call_id}/hangup")
async def hangup_call(call_id: str):
    """Manually disconnect an active or ringing call from the UI."""
    record = await call_service.get_phone_call(call_id)
    if not record:
        raise HTTPException(status_code=404, detail="Call not found.")
    if record["status"] in call_service.FINAL_STATUSES:
        return {"status": record["status"], "hung_up": True}

    carrier, _ = telephony.configuration()
    hung_up = False
    if carrier and record.get("call_sid"):
        hung_up = await carrier.hangup(record["call_sid"])
    call_stream.end_stream(call_id)
    final_status = "cancelled" if record["status"] in {"queued", "initiated", "ringing"} else "completed"
    await call_service.update_phone_call_status(call_id=call_id, status=final_status)
    return {"status": final_status, "hung_up": hung_up}


async def _signed_callback(request: Request, provider: str):
    carrier, _ = telephony.configuration()
    if not carrier or carrier.name != provider:
        raise HTTPException(404, "Inactive phone provider")
    # Never trust Host or forwarded headers to build the URL used for verification.
    path = request.url.path
    if request.url.query:
        path += "?" + request.url.query
    try:
        if request.headers.get("content-type", "").split(";")[0] == "application/json":
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError
            params = {k: str(v) for k, v in body.items()}
        else:
            form = await request.form()
            if len(form.multi_items()) != len(form):
                raise ValueError
            params = {k: str(v) for k, v in form.items()}
        valid = len(request.query_params.multi_items()) == len(request.query_params) and carrier.verify(
            request.headers, path, params
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        logger.warning("Rejected invalid %s callback signature", provider)
        raise HTTPException(403, "Invalid callback signature")
    sid = params.get(carrier.call_key)
    if not sid:
        raise HTTPException(400, "Missing carrier call identifier")
    return carrier, params, sid


@app.post("/api/calls/plivo/answer")
async def answer_call(request: Request, call_id: str = ""):
    carrier, params, sid = await _signed_callback(request, "plivo")
    is_inbound = False
    record = None
    if call_id:
        record = await call_service.get_phone_call(call_id)
        if not record or record["status"] in call_service.FINAL_STATUSES:
            raise HTTPException(404, "Unknown or closed call")
        await call_service.update_phone_call_status(call_id=call_id, call_sid=sid, status="in-progress")
    else:
        if params.get("Direction", "inbound").lower() != "inbound":
            raise HTTPException(400, "Missing outbound call ID")
        call_id = await call_service.register_inbound("plivo", sid, params.get("From", ""))
        is_inbound = True
    if plivo_voice_service.use_plivo_getinput(record if call_id else None):
        xml = await plivo_voice_service.handle_plivo_answer(call_id, is_inbound)
    else:
        xml = carrier.stream_xml(call_id)
    return Response(content=xml, media_type="application/xml")


@app.post("/api/calls/plivo/turn")
async def plivo_speech_turn(request: Request, call_id: str, retry: int = 0):
    _, params, sid = await _signed_callback(request, "plivo")
    record = await call_service.get_phone_call(call_id)
    if not record or (record["call_sid"] and record["call_sid"] != sid):
        raise HTTPException(404, "Unknown call")
    xml = await plivo_voice_service.handle_plivo_speech_turn(call_id, params, retry)
    return Response(content=xml, media_type="application/xml")


@app.get("/api/calls/audio/{clip_id}.mp3")
async def get_call_audio_clip(clip_id: str):
    """Serve cached TTS clips for Plivo <GetInput> <Play>."""
    carrier, _ = telephony.configuration()
    audio = call_service.get_cached_audio(clip_id) if carrier else None
    if not audio:
        raise HTTPException(404, "Audio clip not found")
    return Response(content=audio, media_type="audio/wav" if audio.startswith(b"RIFF") else "audio/mpeg")


@app.post("/api/calls/plivo/status")
async def call_status_callback(request: Request, call_id: str = ""):
    carrier, params, sid = await _signed_callback(request, "plivo")
    call_id = call_id or call_service.inbound_id("plivo", sid)
    status = carrier.status(params)
    if status in call_service.FINAL_STATUSES | call_service.ACTIVE_STATUSES:
        await call_service.update_phone_call_status(call_id=call_id, call_sid=sid, status=status)
        if status in call_service.FINAL_STATUSES:
            raw_dur = params.get("Duration") or params.get("BillDuration") or ""
            try:
                dur = int(float(raw_dur)) if raw_dur else 0
            except ValueError:
                dur = 0
            if dur > 0:
                await call_service.add_call_usage(call_id, duration_seconds=dur)
            if sid:
                asyncio.create_task(call_service.sync_plivo_call_cdr(call_id, sid))
            logger.info(
                "Plivo call %s ended status=%s cause=%s",
                call_id, status, params.get("HangupCauseName") or params.get("HangupCause") or "",
            )
            call_stream.end_stream(call_id)
    else:
        logger.warning("Unrecognized plivo status for %s", call_id)
    return {"status": "ok"}


@app.websocket("/ws/call/{call_id}")
async def call_media_websocket(websocket: WebSocket, call_id: str):
    carrier, _ = telephony.configuration()
    if not carrier or websocket.url.query or not carrier.verify(websocket.headers, websocket.url.path):
        logger.warning("Rejected unsigned or invalid call stream")
        await websocket.close(code=1008)
        return
    record = await call_service.get_phone_call(call_id)
    if not record or not record["call_sid"]:
        await websocket.close(code=1008)
        return
    await call_stream.handle_stream(websocket, carrier, record)

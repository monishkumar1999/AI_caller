from typing import Any

from langgraph.config import get_stream_writer

from agents.base import AgentSpec, run_specialist_node
from graph.state import TelecallerState
from services.appointment_store import (
    create_appointment,
    extract_appointment_record,
    get_appointment_summary,
    list_appointments,
)

AGENT_SPEC = AgentSpec(
    id="support_scheduler",
    label="Support & Booking Agent",
    description="Handles demo bookings, callbacks, contact requests, and admin appointment reports.",
    use_rag=True,
    system_prompt=(
        "You are the Support and Booking Specialist agent. "
        "Help the user schedule a demo, book an appointment, request a callback, or reach customer support using the contact details in the Knowledge Base Context. "
        "If the user provides their name or contact details (phone/email) to book an appointment or callback, confirm the booking clearly in 1-2 plain-text sentences, "
        "and at the very end output one line starting with APPOINTMENT_RECORD: followed by valid JSON with keys \"customer_name\", \"contact\", \"preferred_time\", and \"topic\". "
        "If they have not provided their name or contact yet, ask politely for their name, phone/email, and preferred time (do NOT output APPOINTMENT_RECORD yet). "
        "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
    ),
)

_REPORT_HINTS = (
    "appointment report",
    "appointments report",
    "admin report",
    "show appointment",
    "show appointments",
    "list appointment",
    "list appointments",
    "booked appointment",
    "booked appointments",
    "booking report",
    "all appointments",
)


def _is_report_request(message: str) -> bool:
    lowered = message.strip().lower()
    return any(hint in lowered for hint in _REPORT_HINTS)


async def support_scheduler_node(state: TelecallerState) -> dict[str, Any]:
    """LangGraph node for Support & Booking Specialist with DB storage and live Admin Report."""
    writer = get_stream_writer()

    if _is_report_request(state["user_message"]):
        summary = await get_appointment_summary()
        items = await list_appointments()
        msg = (
            f"Here is the live Admin Appointment Report: "
            f"{summary['total']} total ({summary['pending']} pending, "
            f"{summary['confirmed']} confirmed, {summary['completed']} completed)."
        )
        if writer:
            writer({"type": "token", "token": msg})
        return {
            "reply": msg,
            "appointment": None,
            "admin_report": {"summary": summary, "appointments": items},
        }

    result = await run_specialist_node(state, AGENT_SPEC, stream_tokens=False)
    raw_reply = result.get("reply", "")
    clean_reply, record = extract_appointment_record(raw_reply)

    if clean_reply and writer:
        writer({"type": "token", "token": clean_reply})

    saved_appointment = None
    if record:
        try:
            saved_appointment = await create_appointment(
                customer_name=record["customer_name"],
                contact=record["contact"],
                preferred_time=record["preferred_time"],
                topic=record["topic"] or state["user_message"][:120],
                conversation_id=state.get("conversation_id"),
                source_message=state["user_message"],
            )
        except Exception as exc:
            print(f"[DB] create_appointment failed: {exc}", flush=True)

    return {
        "reply": clean_reply,
        "appointment": saved_appointment,
        "admin_report": None,
    }

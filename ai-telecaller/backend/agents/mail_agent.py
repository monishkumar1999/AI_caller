import asyncio
from typing import Any, Literal

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.base import AgentSpec, run_specialist_node
from graph.state import EmailDraftPayload, TelecallerState
from services.mail_service import extract_email_draft, send_email_smtp

AGENT_SPEC = AgentSpec(
    id="mail_agent",
    label="Mail & Approval Agent",
    description="Drafts emails from your instructions and waits for human approval before sending.",
    use_rag=True,
    system_prompt=(
        "You are the Mail and Approval Specialist agent. "
        "Draft a clear, polite email based on the user's request and any relevant Knowledge Base Context (such as company contact email or service details). "
        "NEVER claim the email has already been sent—always ask the user to review and approve it first. "
        "Write a short 1-sentence intro in plain text (no asterisks or backticks), and at the very end output exactly one line starting with EMAIL_DRAFT: followed by valid JSON with keys \"to\", \"subject\", and \"body\". "
        "Example:\n"
        "I have drafted the email for your approval.\n"
        "EMAIL_DRAFT: {\"to\": \"ramkumar@micandmac.net\", \"subject\": \"Demo Request\", \"body\": \"Hello, I would like to schedule a demo.\"}"
    ),
)


async def draft_email_node(state: TelecallerState) -> dict[str, Any]:
    """Generate an email draft without streaming raw JSON, then emit the clean intro."""
    writer = get_stream_writer()
    result = await run_specialist_node(state, AGENT_SPEC, stream_tokens=False)
    raw_reply = result.get("reply", "")
    clean_reply, draft = extract_email_draft(raw_reply)

    if clean_reply and writer:
        writer({"type": "token", "token": clean_reply})

    draft_payload: EmailDraftPayload | None = None
    if draft:
        draft_payload = {
            "to": draft.get("to", ""),
            "subject": draft.get("subject", ""),
            "body": draft.get("body", ""),
        }

    return {
        "reply": clean_reply,
        "email_draft": draft_payload,
        "human_approval_required": draft_payload is not None,
        "approval_status": "pending" if draft_payload is not None else None,
    }


def has_draft_edge(state: TelecallerState) -> Literal["human_approval", "done"]:
    """Sub-edge: pause for human approval only when a structured draft was produced."""
    if state.get("email_draft"):
        return "human_approval"
    return "done"


def human_approval_node(state: TelecallerState) -> dict[str, Any]:
    """HITL interrupt node: pauses the graph until the human approves or rejects."""
    draft = state.get("email_draft") or {"to": "", "subject": "", "body": ""}
    decision = interrupt(
        {
            "type": "email_approval",
            "draft": draft,
            "clean_reply": state.get("reply", ""),
        }
    )

    if isinstance(decision, dict) and decision.get("approved"):
        updated_draft: EmailDraftPayload = {
            "to": str(decision.get("to", draft.get("to", ""))).strip(),
            "subject": str(decision.get("subject", draft.get("subject", ""))).strip(),
            "body": str(decision.get("body", draft.get("body", ""))).strip(),
        }
        return {
            "email_draft": updated_draft,
            "approval_status": "approved",
            "human_approval_required": False,
        }

    return {
        "approval_status": "rejected",
        "human_approval_required": False,
    }


def approval_decision_edge(state: TelecallerState) -> Literal["send_email", "reject_email"]:
    """Sub-edge: dispatch SMTP only when explicitly approved by the human."""
    if state.get("approval_status") == "approved":
        return "send_email"
    return "reject_email"


async def send_email_node(state: TelecallerState) -> dict[str, Any]:
    """Send the human-approved email via SMTP."""
    draft = state.get("email_draft") or {"to": "", "subject": "", "body": ""}
    await asyncio.to_thread(
        send_email_smtp,
        draft.get("to", ""),
        draft.get("subject", ""),
        draft.get("body", ""),
    )
    return {
        "approval_status": "sent",
        "mail_result": f"Email sent to {draft.get('to', '')}",
    }


def reject_email_node(state: TelecallerState) -> dict[str, Any]:
    """Record human rejection without sending any email."""
    return {
        "approval_status": "rejected",
        "mail_result": "Email cancelled by user.",
    }


def build_mail_subgraph():
    """Compile the Mail & HITL Approval subgraph with conditional sub-edges."""
    builder = StateGraph(TelecallerState)
    builder.add_node("draft_email", draft_email_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("send_email", send_email_node)
    builder.add_node("reject_email", reject_email_node)

    builder.add_edge(START, "draft_email")
    builder.add_conditional_edges(
        "draft_email",
        has_draft_edge,
        {"human_approval": "human_approval", "done": END},
    )
    builder.add_conditional_edges(
        "human_approval",
        approval_decision_edge,
        {"send_email": "send_email", "reject_email": "reject_email"},
    )
    builder.add_edge("send_email", END)
    builder.add_edge("reject_email", END)
    return builder.compile()

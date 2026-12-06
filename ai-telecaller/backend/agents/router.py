from typing import Any, Literal

from agents.base import AgentSpec
from agents.general_assistant import AGENT_SPEC as GENERAL_SPEC
from agents.mail_agent import AGENT_SPEC as MAIL_SPEC
from agents.rag_researcher import AGENT_SPEC as RAG_SPEC
from agents.support_scheduler import AGENT_SPEC as SUPPORT_SPEC
from graph.state import TelecallerState

AGENTS: dict[str, AgentSpec] = {
    RAG_SPEC.id: RAG_SPEC,
    SUPPORT_SPEC.id: SUPPORT_SPEC,
    GENERAL_SPEC.id: GENERAL_SPEC,
    MAIL_SPEC.id: MAIL_SPEC,
}

_MAIL_KEYWORDS = (
    "send mail",
    "send email",
    "send an email",
    "send a mail",
    "email to",
    "mail to",
    "write an email",
    "write a mail",
    "draft email",
    "draft mail",
    "compose email",
    "compose mail",
)

_BOOKING_KEYWORDS = (
    "book",
    "schedule",
    "appointment",
    "appointments",
    "demo",
    "callback",
    "call back",
    "support",
    "ticket",
    "issue",
    "help me contact",
    "talk to sales",
    "meeting",
    "admin report",
)

_GREETING_ONLY = {
    "hi",
    "hello",
    "hey",
    "hii",
    "vanakkam",
    "good morning",
    "good evening",
    "thanks",
    "thank you",
}

_GENERAL_HINTS = (
    "weather",
    "culture",
    "history",
    "capital of",
    "who is",
    "what is python",
    "joke",
    "translate",
)


def route_to_agent(message: str, requested_agent: str | None = None) -> AgentSpec:
    """Route a user message to the best specialist agent (or honor an explicit pin)."""
    if requested_agent and requested_agent != "auto":
        if requested_agent not in AGENTS:
            raise ValueError(
                f"Unsupported agent '{requested_agent}'. Choose from: auto, {', '.join(AGENTS)}."
            )
        return AGENTS[requested_agent]

    lowered = message.strip().lower()
    cleaned = lowered.rstrip("!?., ")

    if cleaned in _GREETING_ONLY:
        return AGENTS["general_assistant"]

    if any(kw in lowered for kw in _MAIL_KEYWORDS):
        return AGENTS["mail_agent"]

    if any(kw in lowered for kw in _BOOKING_KEYWORDS):
        return AGENTS["support_scheduler"]

    if any(hint in lowered for hint in _GENERAL_HINTS) and not any(
        term in lowered for term in ("company", "mic", "mac", "service", "product", "price", "office")
    ):
        return AGENTS["general_assistant"]

    return AGENTS["rag_researcher"]


def route_agent_node(state: TelecallerState) -> dict[str, Any]:
    """Supervisor node that selects the target specialist agent and stores routing state."""
    spec = route_to_agent(state["user_message"], state.get("requested_agent"))
    return {
        "selected_agent": spec.id,
        "agent_label": spec.label,
        "use_rag": spec.use_rag,
        "sources": [],
        "email_draft": None,
        "human_approval_required": False,
        "approval_status": None,
        "mail_result": None,
    }


def route_rag_edge(state: TelecallerState) -> Literal["retrieve_context", "general_assistant"]:
    """Conditional edge: fetch pgvector context only for RAG-enabled specialists."""
    if state.get("use_rag"):
        return "retrieve_context"
    return "general_assistant"


def route_specialist_edge(
    state: TelecallerState,
) -> Literal["rag_researcher", "support_scheduler", "mail_agent"]:
    """Conditional sub-edge: dispatch to the selected RAG-enabled specialist."""
    selected = state.get("selected_agent", "rag_researcher")
    if selected in ("support_scheduler", "mail_agent"):
        return selected
    return "rag_researcher"

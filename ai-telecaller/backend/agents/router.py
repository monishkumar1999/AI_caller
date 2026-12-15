from typing import Any, Literal

from agents.base import AgentSpec
from agents.general_assistant import AGENT_SPEC as GENERAL_SPEC
from agents.mail_agent import AGENT_SPEC as MAIL_SPEC
from agents.rag_researcher import AGENT_SPEC as RAG_SPEC
from agents.support_scheduler import AGENT_SPEC as SUPPORT_SPEC
from graph.state import TelecallerState
from services import spoken_tamil
from services.intent_router import classify_intent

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


def route_to_agent(
    message: str,
    requested_agent: str | None = None,
    history: list[dict[str, str]] | None = None,
    runtime_config: dict[str, str] | None = None,
) -> AgentSpec:
    """Route a user message to the best specialist agent (or honor an explicit pin)."""
    if requested_agent and requested_agent != "auto":
        if requested_agent not in AGENTS:
            raise ValueError(
                f"Unsupported agent '{requested_agent}'. Choose from: auto, {', '.join(AGENTS)}."
            )
        return AGENTS[requested_agent]

    decision = classify_intent(message, history=history, runtime_config=runtime_config)
    return AGENTS[decision.target_agent]


def route_agent_node(state: TelecallerState) -> dict[str, Any]:
    """Supervisor node that selects the target specialist agent and stores routing state."""
    requested = state.get("requested_agent")
    history = state.get("history", [])
    runtime_cfg = state.get("runtime_config")
    decision = classify_intent(state["user_message"], history=history, runtime_config=runtime_cfg)

    if requested and requested != "auto":
        spec = route_to_agent(state["user_message"], requested, history=history, runtime_config=runtime_cfg)
        use_rag = spec.use_rag
    elif state.get("phone_tamil") and spoken_tamil.small_talk(state["user_message"]):
        spec = GENERAL_SPEC
        use_rag = False
    else:
        spec = AGENTS[decision.target_agent]
        use_rag = decision.use_rag

    return {
        "intent": decision.intent,
        "selected_agent": spec.id,
        "agent_label": spec.label,
        "use_rag": use_rag,
        "sources": [],
        "email_draft": None,
        "human_approval_required": False,
        "approval_status": None,
        "mail_result": None,
    }


def route_rag_edge(state: TelecallerState) -> Literal["retrieve_context", "general_assistant", "support_scheduler"]:
    """Conditional edge: fetch pgvector context only when intent requires RAG."""
    if state.get("use_rag"):
        return "retrieve_context"
    if state.get("selected_agent") == "support_scheduler":
        return "support_scheduler"
    return "general_assistant"


def route_specialist_edge(
    state: TelecallerState,
) -> Literal["rag_researcher", "support_scheduler", "mail_agent"]:
    """Conditional sub-edge: dispatch to the selected RAG-enabled specialist."""
    selected = state.get("selected_agent", "rag_researcher")
    if selected in ("support_scheduler", "mail_agent"):
        return selected
    return "rag_researcher"

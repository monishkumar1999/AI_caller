from typing import Any, Literal, TypedDict


class EmailDraftPayload(TypedDict):
    """Structured email draft awaiting human approval."""

    to: str
    subject: str
    body: str


class TelecallerState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes, conditional edges, and subgraphs."""

    # Request inputs
    conversation_id: str
    user_message: str
    history: list[dict[str, str]]
    phone_instructions: str
    phone_tamil: bool
    provider: str
    model: str
    api_key: str
    requested_agent: str
    history_limit: int
    top_k: int | None
    max_tokens: int | None

    # Runtime configuration (always available, independent of RAG)
    runtime_config: dict[str, str]

    # Routing metadata
    intent: str
    selected_agent: str
    agent_label: str
    use_rag: bool

    # Knowledge retrieval
    sources: list[str]

    # Generation output
    reply: str

    # Mail & Human-in-the-Loop (HITL) subgraph state
    email_draft: EmailDraftPayload | None
    human_approval_required: bool
    approval_status: Literal["pending", "approved", "rejected", "sent", "failed"] | None
    mail_result: str | None

    # Appointment booking output
    appointment: dict[str, Any] | None
    admin_report: dict[str, Any] | None

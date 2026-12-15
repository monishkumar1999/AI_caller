from dataclasses import dataclass
from typing import Any

from langgraph.config import get_stream_writer

from graph.state import TelecallerState
from services.intent_router import format_runtime_config
from services.llm_service import stream_chat_tokens


@dataclass(frozen=True)
class AgentSpec:
    """Definition of a specialist agent in the LangGraph multi-agent pipeline."""

    id: str
    label: str
    description: str
    use_rag: bool
    system_prompt: str


def build_system_prompt(
    spec: AgentSpec,
    sources: list[str],
    runtime_config: dict[str, str] | None = None,
    use_rag_override: bool | None = None,
) -> str:
    """Attach runtime configuration (always) and retrieved Knowledge Base Context (only when RAG ran)."""
    parts = [spec.system_prompt]
    runtime_block = format_runtime_config(runtime_config)
    if runtime_block:
        parts.append(f"Agent Runtime Configuration (always authoritative):\n{runtime_block}")

    rag_active = spec.use_rag if use_rag_override is None else use_rag_override
    if rag_active:
        context_block = (
            "\n\n---\n\n".join(sources)
            if sources
            else (
                "No additional knowledge base documents matched this query. "
                "Answer using your Agent Runtime Configuration and conversation history if applicable. "
                "Do not invent specific company prices, unconfigured facts, or commitments—only if a "
                "specific factual detail is genuinely unavailable, politely offer human assistance or a callback."
            )
        )
        parts.append(f"Knowledge Base Context:\n{context_block}")

    return "\n\n".join(parts)


async def run_specialist_node(
    state: TelecallerState,
    spec: AgentSpec,
    *,
    stream_tokens: bool = True,
) -> dict[str, Any]:
    """Shared execution helper for specialist nodes that stream tokens via LangGraph."""
    writer = get_stream_writer()
    runtime_cfg = state.get("runtime_config")
    use_rag = state.get("use_rag", spec.use_rag)
    if state.get("phone_tamil") and spec.id == "rag_researcher":
        # A single set of voice instructions avoids competing with chat style.
        runtime_block = format_runtime_config(runtime_cfg)
        facts = (
            "\n\n---\n\n".join(state.get("sources", []))
            or "No matching knowledge base documents. Use Agent Runtime Configuration and conversation history; do not invent unconfigured prices or facts."
        )
        augmented_prompt = (
            f"Knowledge Specialist. {state['phone_instructions']}\n"
            + (f"Agent Runtime Configuration:\n{runtime_block}\n" if runtime_block else "")
            + f"Knowledge Base Context:\n{facts}"
        )
    else:
        augmented_prompt = build_system_prompt(
            spec,
            state.get("sources", []),
            runtime_config=runtime_cfg,
            use_rag_override=use_rag,
        )
        if state.get("phone_instructions"):
            augmented_prompt += "\n\n" + state["phone_instructions"]

    reply_parts: list[str] = []
    async for token in stream_chat_tokens(
        provider=state["provider"],
        model=state["model"],
        api_key=state.get("api_key", ""),
        system_prompt=augmented_prompt,
        history=state.get("history", []),
        user_message=state["user_message"],
        history_limit=state.get("history_limit", 10),
        max_tokens_override=state.get("max_tokens"),
    ):
        clean_token = token.replace("*", "")
        if clean_token:
            reply_parts.append(clean_token)
            if stream_tokens and writer:
                writer({"type": "token", "token": clean_token})

    return {"reply": "".join(reply_parts).strip()}

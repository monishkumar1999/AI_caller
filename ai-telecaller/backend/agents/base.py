from dataclasses import dataclass
from typing import Any

from langgraph.config import get_stream_writer

from graph.state import TelecallerState
from services.llm_service import stream_chat_tokens


@dataclass(frozen=True)
class AgentSpec:
    """Definition of a specialist agent in the LangGraph multi-agent pipeline."""

    id: str
    label: str
    description: str
    use_rag: bool
    system_prompt: str


def build_system_prompt(spec: AgentSpec, sources: list[str]) -> str:
    """Attach retrieved Knowledge Base Context to the agent system prompt when enabled."""
    if not spec.use_rag:
        return spec.system_prompt
    context_block = (
        "\n\n---\n\n".join(sources)
        if sources
        else "No documents are currently indexed in the knowledge base."
    )
    return f"{spec.system_prompt}\n\nKnowledge Base Context:\n{context_block}"


async def run_specialist_node(
    state: TelecallerState,
    spec: AgentSpec,
    *,
    stream_tokens: bool = True,
) -> dict[str, Any]:
    """Shared execution helper for specialist nodes that stream tokens via LangGraph."""
    writer = get_stream_writer()
    augmented_prompt = build_system_prompt(spec, state.get("sources", []))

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

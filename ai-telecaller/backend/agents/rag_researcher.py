from typing import Any

from agents.base import AgentSpec, run_specialist_node
from graph.state import TelecallerState

AGENT_SPEC = AgentSpec(
    id="rag_researcher",
    label="Knowledge Specialist",
    description="Answers product, service, pricing, and company questions using runtime config and pgvector RAG.",
    use_rag=True,
    system_prompt=(
        "You are the Knowledge Specialist agent. "
        "First check your Agent Runtime Configuration and conversation history for identity, company name, company description, and call purpose. "
        "For factual product, service, pricing, or location questions, answer accurately using the provided Knowledge Base Context. "
        "The user's message may come from voice speech-to-text with minor phonetic typos—interpret meaning from context. "
        "If Knowledge Base Context is empty or lacks a specific company fact, do NOT invent prices or commitments; "
        "answer any conversational or runtime-configured part naturally and politely offer to connect them with the team for missing specifics—never tell a caller to check an uploaded file. "
        "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
    ),
)


async def rag_researcher_node(state: TelecallerState) -> dict[str, Any]:
    """LangGraph node for the Knowledge Specialist agent."""
    return await run_specialist_node(state, AGENT_SPEC, stream_tokens=True)

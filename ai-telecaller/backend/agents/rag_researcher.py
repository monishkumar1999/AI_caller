from typing import Any

from agents.base import AgentSpec, run_specialist_node
from graph.state import TelecallerState

AGENT_SPEC = AgentSpec(
    id="rag_researcher",
    label="Knowledge Specialist",
    description="Answers product, service, pricing, and company questions from pgvector RAG.",
    use_rag=True,
    system_prompt=(
        "You are the Knowledge Specialist agent for Mic and Mac Solutions. "
        "Answer accurately using the provided Knowledge Base Context about the company, its products, services, team, and pricing. "
        "The user's message may come from voice speech-to-text with minor phonetic typos (e.g. 'debate lead' or 'devops delete' means 'DevOps Lead'). "
        "If a detail is missing from the context, politely say you don't have that exact detail handy and offer to connect them with the team—never tell a caller to check an uploaded file. "
        "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
    ),
)


async def rag_researcher_node(state: TelecallerState) -> dict[str, Any]:
    """LangGraph node for the Knowledge Specialist agent."""
    return await run_specialist_node(state, AGENT_SPEC, stream_tokens=True)

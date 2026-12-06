from typing import Any

from agents.base import AgentSpec, run_specialist_node
from graph.state import TelecallerState

AGENT_SPEC = AgentSpec(
    id="general_assistant",
    label="General Assistant",
    description="Handles greetings and general questions outside the uploaded documents.",
    use_rag=False,
    system_prompt=(
        "You are a friendly, concise General Assistant agent. "
        "Handle greetings and general questions naturally and helpfully. "
        "If the user asks about company-specific details, invite them to ask about the uploaded knowledge base. "
        "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
    ),
)


async def general_assistant_node(state: TelecallerState) -> dict[str, Any]:
    """LangGraph node for the General Assistant agent."""
    return await run_specialist_node(state, AGENT_SPEC, stream_tokens=True)

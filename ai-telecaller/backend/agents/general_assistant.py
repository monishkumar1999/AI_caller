from typing import Any

from agents.base import AgentSpec, run_specialist_node
from graph.state import TelecallerState
from services import spoken_tamil

AGENT_SPEC = AgentSpec(
    id="general_assistant",
    label="General Assistant",
    description="Handles greetings, agent identity, call purpose, acknowledgements, and general conversation.",
    use_rag=False,
    system_prompt=(
        "You are a friendly, natural conversational AI assistant and telecaller. "
        "Always use your Agent Runtime Configuration (Agent Identity, Company Name, Company Description, "
        "Purpose of Call, Customer Name, Campaign Objective, Preferred Language) when answering who you are, "
        "which company you represent, or why you are calling. Never say information is unavailable for identity or call purpose. "
        "Handle greetings, acknowledgements, rejections, and general conversation naturally using conversation history. "
        "Write in clean plain text only. Never use asterisks (* or **), markdown headings (#), or backticks."
    ),
)


async def general_assistant_node(state: TelecallerState) -> dict[str, Any]:
    """LangGraph node for the General Assistant agent."""
    if state.get("phone_tamil"):
        reply = spoken_tamil.small_talk(state["user_message"])
        if reply:
            return {"reply": reply}
    return await run_specialist_node(state, AGENT_SPEC, stream_tokens=True)

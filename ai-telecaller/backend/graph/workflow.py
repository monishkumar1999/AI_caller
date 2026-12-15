from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.general_assistant import general_assistant_node
from agents.mail_agent import build_mail_subgraph
from agents.rag_researcher import rag_researcher_node
from agents.router import route_agent_node, route_rag_edge, route_specialist_edge
from agents.support_scheduler import support_scheduler_node
from graph.state import TelecallerState
from services import spoken_tamil
from services.rag_service import lookup_knowledge_base


async def retrieve_context_node(state: TelecallerState) -> dict[str, Any]:
    """Fetch top-k pgvector chunks for RAG-enabled specialist nodes."""
    message = state["user_message"]
    history = state.get("history", [])
    last_user_msg = next(
        (m.get("content", "").strip() for m in reversed(history) if m.get("role") == "user" and m.get("content", "").strip()),
        "",
    )
    search_query = f"{last_user_msg}\n{message}" if last_user_msg and len(message) < 80 else message
    if state.get("phone_tamil"):
        search_query = spoken_tamil.search_query(message, last_user_msg) or search_query

    sources: list[str] = []
    try:
        sources = await lookup_knowledge_base(search_query, k=state.get("top_k"))
    except Exception as exc:
        print(f"[RAG] lookup_knowledge_base failed: {exc}", flush=True)
    return {"sources": sources}


def build_telecaller_graph():
    """Compile the production LangGraph multi-agent workflow with HITL checkpointing."""
    builder = StateGraph(TelecallerState)

    builder.add_node("router", route_agent_node)
    builder.add_node("retrieve_context", retrieve_context_node)
    builder.add_node("general_assistant", general_assistant_node)
    builder.add_node("rag_researcher", rag_researcher_node)
    builder.add_node("support_scheduler", support_scheduler_node)
    builder.add_node("mail_agent", build_mail_subgraph())

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_rag_edge,
        {
            "retrieve_context": "retrieve_context",
            "general_assistant": "general_assistant",
            "support_scheduler": "support_scheduler",
        },
    )
    builder.add_conditional_edges(
        "retrieve_context",
        route_specialist_edge,
        {
            "rag_researcher": "rag_researcher",
            "support_scheduler": "support_scheduler",
            "mail_agent": "mail_agent",
        },
    )

    builder.add_edge("general_assistant", END)
    builder.add_edge("rag_researcher", END)
    builder.add_edge("support_scheduler", END)
    builder.add_edge("mail_agent", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


telecaller_graph = build_telecaller_graph()

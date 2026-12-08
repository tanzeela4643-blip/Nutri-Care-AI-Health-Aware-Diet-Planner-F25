"""LangGraph autonomous agent orchestrator for Nutri-Care AI."""

import json
import os
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from sqlalchemy import select

from agent.prompts import SYSTEM_PROMPT
from agent.state import NutriCareAgentState
from agent.tools import build_nutricare_tools
from database.connection import SessionLocal, get_db_session
from database.models import ConversationMessage

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
MAX_AGENT_STEPS = 8


def get_gemini_api_key(override_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit override or environment variables."""
    if override_key and override_key.strip():
        return override_key.strip()
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain/Gemini message content (string or structured parts) into clean text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


def create_gemini_llm(api_key: str, model_name: Optional[str] = None) -> ChatGoogleGenerativeAI:
    """Instantiate Gemini chat model via langchain-google-genai."""
    resolved_model = (model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=api_key,
        temperature=0.25,
    )


def build_agent_graph(llm: Any, tools: list):
    """Build and compile the LangGraph reasoning + tool-execution StateGraph."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def reasoner_node(state: NutriCareAgentState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        events = list(state.get("tool_events", []))
        if isinstance(response, AIMessage) and getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                events.append(
                    {
                        "tool": tc.get("name", "unknown"),
                        "args": tc.get("args", {}),
                        "status": "invoked",
                    }
                )
        return {
            "messages": [response],
            "tool_events": events,
            "steps_taken": state.get("steps_taken", 0) + 1,
        }

    def tools_wrapper_node(state: NutriCareAgentState) -> dict:
        result = tool_node.invoke(state)
        events = list(state.get("tool_events", []))
        for msg in result.get("messages", []):
            if isinstance(msg, ToolMessage):
                preview = _extract_text_content(msg.content)
                events.append(
                    {
                        "tool": msg.name or "tool",
                        "output_preview": preview[:500] + ("..." if len(preview) > 500 else ""),
                        "status": "completed",
                    }
                )
        return {
            "messages": result.get("messages", []),
            "tool_events": events,
        }

    def route_after_reasoner(state: NutriCareAgentState) -> str:
        if state.get("steps_taken", 0) >= MAX_AGENT_STEPS:
            return END
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(NutriCareAgentState)
    graph.add_node("reasoner", reasoner_node)
    graph.add_node("tools", tools_wrapper_node)
    graph.add_edge(START, "reasoner")
    graph.add_conditional_edges("reasoner", route_after_reasoner, {"tools": "tools", END: END})
    graph.add_edge("tools", "reasoner")
    return graph.compile()


def load_conversation_history(
    user_id: int,
    session_id: str = "default",
    limit: int = 20,
    session_factory=SessionLocal,
) -> list[dict]:
    """Load persisted chat history for a user session."""
    with get_db_session(session_factory) as session:
        rows = session.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.user_id == user_id,
                ConversationMessage.session_id == session_id,
            )
            .order_by(ConversationMessage.id.asc())
        ).all()
        recent = rows[-limit:]
        return [
            {
                "id": r.id,
                "role": r.role,
                "content": r.content,
                "tool_events": json.loads(r.tool_calls_json or "[]"),
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in recent
        ]


def clear_conversation_history(
    user_id: int,
    session_id: str = "default",
    session_factory=SessionLocal,
) -> int:
    """Delete conversation history for a user session."""
    with get_db_session(session_factory) as session:
        rows = session.scalars(
            select(ConversationMessage).where(
                ConversationMessage.user_id == user_id,
                ConversationMessage.session_id == session_id,
            )
        ).all()
        count = len(rows)
        for row in rows:
            session.delete(row)
        return count


def run_nutricare_agent(
    user_message: str,
    user_id: int = 1,
    session_id: str = "default",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    llm_override: Any = None,
    session_factory=SessionLocal,
    persist_history: bool = True,
) -> dict:
    """Execute one autonomous Nutri-Care AI reasoning turn using LangGraph + Gemini API."""
    clean_input = (user_message or "").strip()
    if not clean_input:
        return {
            "ok": False,
            "response": "Please enter a nutrition question or request so I can help.",
            "tool_events": [],
            "error": "empty_input",
        }

    resolved_key = get_gemini_api_key(api_key)
    if llm_override is None and not resolved_key:
        return {
            "ok": False,
            "response": (
                "Gemini API key is not configured yet, so live AI reasoning cannot run right now. "
                "Add `GEMINI_API_KEY` in **Settings** or your `.env` file to unlock autonomous chat. "
                "Meanwhile, all deterministic tools (Profile targets, 7-Day Diet Planner, Food Analyzer, "
                "Food Tracker, and Grocery Assistant) remain fully functional in the sidebar."
            ),
            "tool_events": [],
            "error": "missing_api_key",
        }

    # Build message history for context
    history_rows = load_conversation_history(
        user_id=user_id, session_id=session_id, limit=12, session_factory=session_factory
    )
    lc_messages = []
    for item in history_rows:
        if item["role"] == "user":
            lc_messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            lc_messages.append(AIMessage(content=item["content"]))
    lc_messages.append(HumanMessage(content=clean_input))

    tools = build_nutricare_tools(user_id=user_id, session_factory=session_factory)

    try:
        llm = llm_override or create_gemini_llm(resolved_key, model_name=model_name)
        graph = build_agent_graph(llm, tools)
        final_state = graph.invoke(
            {
                "messages": lc_messages,
                "user_id": user_id,
                "session_id": session_id,
                "tool_events": [],
                "pending_confirmation": None,
                "steps_taken": 0,
            }
        )
        final_msg = final_state["messages"][-1]
        answer = _extract_text_content(final_msg.content) or "Action completed."
        tool_events = final_state.get("tool_events", [])

        if persist_history:
            with get_db_session(session_factory) as session:
                session.add(
                    ConversationMessage(
                        user_id=user_id,
                        session_id=session_id,
                        role="user",
                        content=clean_input,
                        tool_calls_json="[]",
                    )
                )
                session.add(
                    ConversationMessage(
                        user_id=user_id,
                        session_id=session_id,
                        role="assistant",
                        content=answer,
                        tool_calls_json=json.dumps(tool_events),
                    )
                )

        return {
            "ok": True,
            "response": answer,
            "tool_events": tool_events,
            "error": None,
        }
    except Exception as exc:
        err_text = str(exc)
        return {
            "ok": False,
            "response": (
                "Nutri-Care AI encountered an API error while contacting Gemini, so no unverified response "
                f"was generated. Details: `{err_text[:220]}`. "
                "Please check your API key/network or use the direct sidebar pages while Gemini is unavailable."
            ),
            "tool_events": [],
            "error": err_text,
        }


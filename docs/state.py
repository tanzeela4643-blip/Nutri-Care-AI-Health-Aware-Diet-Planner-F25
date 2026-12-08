"""LangGraph state definition for Nutri-Care AI."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class NutriCareAgentState(TypedDict):
    """Shared state flowing through the Nutri-Care LangGraph workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_id: int
    session_id: str
    tool_events: list[dict[str, Any]]
    pending_confirmation: dict[str, Any] | None
    steps_taken: int

"""Shared LangGraph state definitions."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


Route = Literal["general", "web", "rag"]


class AgentState(TypedDict, total=False):
    """State passed between graph nodes."""

    session_id: str
    user_message: str
    history: list[dict[str, str]]
    route: Route
    context: str
    answer: str
    mode_used: str
    sources_used: list[str]
    error: str | None
    metadata: dict[str, Any]
    force_mode: Route | None



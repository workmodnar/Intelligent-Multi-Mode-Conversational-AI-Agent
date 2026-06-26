"""LangGraph workflow for intelligent multi-mode chat."""

from __future__ import annotations

import logging
from typing import Callable

from langgraph.graph import END, StateGraph

from agent.llm import OllamaLLM, build_messages
from agent.memory import ChatMemory
from agent.rag_tool import RAGTool
from agent.router import IntentRouter
from agent.state import AgentState, Route
from agent.web_tool import WebSearchTool

logger = logging.getLogger(__name__)


GENERAL_SYSTEM_PROMPT = """
You are a helpful conversational AI assistant.
Answer using general knowledge only. Do not claim to have checked live web data or uploaded documents.
Use recent conversation context for follow-up questions.
If the user asks what they previously asked, answer from the provided conversation context.
"""


RAG_SYSTEM_PROMPT = """
You answer using uploaded enterprise document context.
If the context does not contain enough information, say that the uploaded knowledge base does not answer it.
Include concise citations by naming the source files when relevant.
"""


class MultiModeAgent:
    """Production-oriented LangGraph agent that invokes exactly one response path."""

    def __init__(
        self,
        llm: OllamaLLM | None = None,
        memory: ChatMemory | None = None,
        rag_tool: RAGTool | None = None,
        web_tool: WebSearchTool | None = None,
        router: IntentRouter | None = None,
    ) -> None:
        self.llm = llm or OllamaLLM()
        self.memory = memory or ChatMemory()
        self.rag_tool = rag_tool or RAGTool()
        self.web_tool = web_tool or WebSearchTool(self.llm)
        self.router = router or IntentRouter(self.llm)
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("load_memory", self._load_memory)
        graph.add_node("route", self._route)
        graph.add_node("general", self._general)
        graph.add_node("web", self._web)
        graph.add_node("rag", self._rag)
        graph.add_node("store_memory", self._store_memory)

        graph.set_entry_point("load_memory")
        graph.add_edge("load_memory", "route")
        graph.add_conditional_edges(
            "route",
            self._select_route,
            {"general": "general", "web": "web", "rag": "rag"},
        )
        graph.add_edge("general", "store_memory")
        graph.add_edge("web", "store_memory")
        graph.add_edge("rag", "store_memory")
        graph.add_edge("store_memory", END)
        return graph.compile()

    def invoke(
        self,
        session_id: str,
        user_message: str,
        on_token: Callable[[str], None] | None = None,
        force_mode: Route | None = None,
    ) -> AgentState:
        """Run one complete chat turn."""
        initial: AgentState = {
            "session_id": session_id,
            "user_message": user_message,
            "sources_used": [],
            "error": None,
            "metadata": {},
            "force_mode": force_mode,
        }
        self.llm.on_token = on_token
        try:
            return self.graph.invoke(initial)
        finally:
            self.llm.on_token = None

    def _load_memory(self, state: AgentState) -> AgentState:
        try:
            history = self.memory.get_context_messages(state["session_id"])
        except Exception:
            logger.exception("Memory retrieval failed")
            history = []
            state["error"] = "Conversation memory is unavailable, so this turn may not use prior context."
        state["history"] = history
        return state

    def _route(self, state: AgentState) -> AgentState:
        if state.get("force_mode"):
            state["route"] = state["force_mode"]
        else:
            uploaded_sources = self.rag_tool.list_sources()
            route = self.router.classify(
                state["user_message"],
                state.get("history", []),
                uploaded_sources=uploaded_sources,
            )
            state["route"] = route
        return state

    @staticmethod
    def _select_route(state: AgentState) -> Route:
        return state.get("route", "general")

    def _general(self, state: AgentState) -> AgentState:
        messages = build_messages(GENERAL_SYSTEM_PROMPT.strip(), state.get("history", []), state["user_message"])
        try:
            stream = self.llm.on_token is not None
            state["answer"] = self.llm.chat(
                messages,
                stream=stream,
                on_token=self.llm.on_token
            )
        except Exception as exc:
            logger.exception("General response failed")
            state["answer"] = str(exc)
            state["error"] = str(exc)
        state["mode_used"] = "GENERAL"
        state["sources_used"] = []
        return state

    def _web(self, state: AgentState) -> AgentState:
        try:
            stream = self.llm.on_token is not None
            answer, sources = self.web_tool.answer(
                state["user_message"],
                state.get("history", []),
                stream=stream,
                on_token=self.llm.on_token
            )
            state["answer"] = answer
            state["sources_used"] = sources
        except Exception as exc:
            logger.exception("Web mode failed")
            state["answer"] = str(exc)
            state["sources_used"] = []
            state["error"] = str(exc)
        state["mode_used"] = "WEB"
        return state

    def _rag(self, state: AgentState) -> AgentState:
        try:
            context, sources = self.rag_tool.retrieve(state["user_message"])
            state["context"] = context
            state["sources_used"] = sources
            if not context:
                msg = "The knowledge base is empty or did not contain relevant information for that question."
                state["answer"] = msg
                if self.llm.on_token:
                    # Stream the fallback message
                    for word in msg.split(" "):
                        self.llm.on_token(word + " ")
            else:
                user_prompt = f"""
Question:
{state["user_message"]}

Retrieved document context:
{context}
"""
                messages = build_messages(RAG_SYSTEM_PROMPT.strip(), state.get("history", []), user_prompt.strip())
                stream = self.llm.on_token is not None
                state["answer"] = self.llm.chat(
                    messages,
                    temperature=0.1,
                    stream=stream,
                    on_token=self.llm.on_token
                )
        except Exception as exc:
            logger.exception("RAG mode failed")
            state["answer"] = str(exc)
            state["sources_used"] = []
            state["error"] = str(exc)
        state["mode_used"] = "RAG"
        return state

    def _store_memory(self, state: AgentState) -> AgentState:
        answer = state.get("answer", "")
        if answer:
            try:
                self.memory.save_turn(state["session_id"], state["user_message"], answer)
            except Exception:
                logger.exception("Memory storage failed")
                state["error"] = "The answer was generated, but storing this turn in memory failed."
        return state


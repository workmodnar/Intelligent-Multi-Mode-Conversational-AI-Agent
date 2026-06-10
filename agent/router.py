"""LLM-based route classifier for the agent graph."""

from __future__ import annotations

import logging
import re

from agent.llm import OllamaLLM
from agent.state import Route

logger = logging.getLogger(__name__)


ROUTER_PROMPT = """
You are an intent router for a chat application.
Choose exactly one route:

general - questions answerable with normal model knowledge or code generation, no external data.
web - requests requiring current/recent/live public information, news, market updates, today/latest/current trends, or source URLs from the internet.
rag - questions about uploaded/internal/enterprise documents, policies, proposals, manuals, files, onboarding, leave policy, or summarizing uploaded content.

Use conversation history to resolve follow-up references.
Return only one lowercase word: general, web, or rag.
"""


class IntentRouter:
    """Route user input through a single execution path."""

    def __init__(self, llm: OllamaLLM | None = None) -> None:
        self.llm = llm or OllamaLLM()

    def classify(self, user_message: str, history: list[dict[str, str]]) -> Route:
        """Classify user intent using the configured LLM."""
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-8:])
        prompt = f"""
{ROUTER_PROMPT}

Recent conversation:
{history_text or "No prior conversation."}

User message:
{user_message}
"""
        try:
            raw = self.llm.complete(prompt.strip(), temperature=0.0).lower()
        except Exception:
            logger.exception("LLM router failed; using conservative fallback")
            return self._fallback(user_message)

        match = re.search(r"\b(general|web|rag)\b", raw)
        if match:
            return match.group(1)  # type: ignore[return-value]
        logger.warning("Unexpected router output: %s", raw)
        return self._fallback(user_message)

    @staticmethod
    def _fallback(user_message: str) -> Route:
        text = user_message.lower()
        if any(word in text for word in ("latest", "today", "current", "recent", "news", "stock", "headline")):
            return "web"
        if any(word in text for word in ("uploaded", "document", "policy", "proposal", "handbook", "onboarding", "leave")):
            return "rag"
        return "general"


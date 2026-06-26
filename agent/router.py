"""LLM-based route classifier for the agent graph."""

from __future__ import annotations

import logging
import re

from agent.llm import OllamaLLM
from agent.state import Route

logger = logging.getLogger(__name__)


ROUTER_PROMPT = """Choose exactly one route (respond with only one word):
general: general knowledge/code.
web: current events/news/latest updates.
rag: uploaded files/policies/documents.
"""


class IntentRouter:
    """Route user input through a single execution path."""

    def __init__(self, llm: OllamaLLM | None = None) -> None:
        self.llm = llm or OllamaLLM()

    def classify(
        self,
        user_message: str,
        history: list[dict[str, str]],
        uploaded_sources: list[str] | None = None,
    ) -> Route:
        """Classify user intent using keyword shortcuts or LLM classification."""
        text = user_message.lower()
        sources = uploaded_sources or []
        has_docs = len(sources) > 0

        # 1. Filename keyword match (only if documents are uploaded)
        if has_docs:
            from pathlib import Path
            import re as std_re
            user_words = set(std_re.findall(r"\b[a-z]{3,}\b", text))
            stop_words = {
                "what", "where", "when", "how", "who", "why", "which", "this", "that",
                "these", "those", "their", "there", "them", "then", "from", "with",
                "about", "your", "file", "document", "info", "data", "read", "show",
                "tell", "find", "search", "get", "need", "please", "help"
            }
            user_keywords = user_words - stop_words

            for source in sources:
                base_name = Path(source).stem.lower()
                source_words = set(std_re.findall(r"\b[a-z]{3,}\b", base_name)) - stop_words
                if user_keywords & source_words:
                    logger.info("Routing to RAG because user query overlaps with source file keywords: %s", source)
                    return "rag"

        # 2. Direct RAG keyword shortcuts (only if documents are uploaded)
        if has_docs and any(word in text for word in (
            "document", "uploaded", "policy", "proposal", "handbook", "onboarding", 
            "leave", "pdf", "docx", "txt", "in this", "the file", "summarize", 
            "about the file", "read the", "context"
        )):
            return "rag"

        # 3. Direct Web keyword shortcuts
        if any(word in text for word in (
            "latest news", "today's news", "current stock", "latest updates", "news today"
        )):
            return "web"

        # 4. Fallback to LLM classification for ambiguous questions
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-8:])
        
        docs_context = ""
        if has_docs:
            docs_list = "\n".join(f"- {s}" for s in sources)
            docs_context = f"\nUploaded documents in the knowledge base:\n{docs_list}\n"

        prompt = f"""
{ROUTER_PROMPT}
{docs_context}
Recent conversation:
{history_text or "No prior conversation."}

User message:
{user_message}
"""
        try:
            raw = self.llm.complete(
                prompt.strip(),
                temperature=0.0,
                options={"num_predict": 5, "num_ctx": 1024}
            ).lower()
        except Exception:
            logger.exception("LLM router failed; using conservative fallback")
            return self._fallback(user_message, has_docs=has_docs)

        match = re.search(r"\b(general|web|rag)\b", raw)
        if match:
            route = match.group(1)
            if route == "rag" and not has_docs:
                return "general"
            return route  # type: ignore[return-value]
        logger.warning("Unexpected router output: %s", raw)
        return self._fallback(user_message, has_docs=has_docs)

    @staticmethod
    def _fallback(user_message: str, has_docs: bool = False) -> Route:
        text = user_message.lower()
        if any(word in text for word in ("latest", "today", "current", "recent", "news", "stock", "headline")):
            return "web"
        if has_docs and any(word in text for word in (
            "uploaded", "document", "policy", "proposal", "handbook", "onboarding", 
            "leave", "pdf", "docx", "txt", "in this", "the file", "summarize"
        )):
            return "rag"
        return "general"


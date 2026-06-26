"""DuckDuckGo web search retrieval and LLM summarization."""

from __future__ import annotations

import logging
from typing import Callable

from ddgs import DDGS

from config import settings
from agent.llm import OllamaLLM

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Search the web and summarize top results."""

    def __init__(self, llm: OllamaLLM | None = None) -> None:
        self.llm = llm or OllamaLLM()

    def search(self, query: str) -> list[dict[str, str]]:
        """Return normalized DuckDuckGo result dictionaries."""
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=settings.web_results))
        except Exception as exc:
            logger.exception("DuckDuckGo search failed")
            raise RuntimeError("Web search is unavailable right now. Check your network connection.") from exc

        normalized: list[dict[str, str]] = []
        for item in results:
            normalized.append(
                {
                    "title": item.get("title", "Untitled"),
                    "url": item.get("href") or item.get("url") or "",
                    "snippet": item.get("body", ""),
                }
            )
        return [item for item in normalized if item["url"]]

    def answer(
        self,
        query: str,
        history: list[dict[str, str]],
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, list[str]]:
        """Search and produce a source-grounded answer."""
        results = self.search(query)
        if not results:
            fallback = "I could not find current web results for that query."
            if on_token:
                for word in fallback.split(" "):
                    on_token(word + " ")
            return fallback, []

        search_context = "\n".join(
            f"{idx}. {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}"
            for idx, item in enumerate(results, start=1)
        )
        history_context = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        prompt = f"""
You are a careful assistant answering with current web search results.
Use only the search context for time-sensitive claims. If the results disagree, say so.

Recent conversation:
{history_context or "No prior conversation."}

User question:
{query}

Search context:
{search_context}

Write a concise answer and mention important caveats. Do not invent sources.
"""
        answer = self.llm.complete(
            prompt.strip(),
            temperature=0.1,
            stream=stream,
            on_token=on_token,
        )
        return answer, [item["url"] for item in results]


"""Ollama LLM runtime helpers."""

from __future__ import annotations

import logging
from typing import Iterable

import requests

from config import settings

logger = logging.getLogger(__name__)


class OllamaUnavailableError(RuntimeError):
    """Raised when the configured Ollama model cannot be reached."""


def _messages_to_prompt(messages: Iterable[dict[str, str]]) -> str:
    return "\n".join(f"{m['role'].title()}: {m['content']}" for m in messages)


class OllamaLLM:
    """Small wrapper around Ollama's chat API."""

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or settings.ollama_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        logger.info("OllamaLLM init: model=%r base_url=%r", self.model, self.base_url)

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        """Generate a non-streaming chat response."""
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "").strip()
        except requests.RequestException:
            if self.base_url.endswith("localhost"):
                fallback = self.base_url.replace("localhost", "127.0.0.1")
                logger.warning("Retrying Ollama request with IPv4 fallback: %s", fallback)
                response_fallback = requests.post(
                    f"{fallback}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": temperature},
                    },
                    timeout=60,
                )
                response_fallback.raise_for_status()
                return response_fallback.json().get("message", {}).get("content", "").strip()
            raise

    def complete(self, prompt: str, temperature: float = 0.2) -> str:
        """Generate a response from a single prompt."""
        return self.chat([{"role": "user", "content": prompt}], temperature=temperature)

    def stream(self, messages: list[dict[str, str]], temperature: float = 0.2):
        """Yield response chunks from Ollama."""
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": temperature},
                },
                timeout=60,
                stream=True,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            if self.base_url.endswith("localhost"):
                logger.warning("Ollama stream failed, retrying with IPv4 fallback")
                response = requests.post(
                    f"{self.base_url.replace('localhost', '127.0.0.1')}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": True,
                        "options": {"temperature": temperature},
                    },
                    timeout=60,
                    stream=True,
                )
                response.raise_for_status()
            else:
                logger.exception("Ollama streaming request failed")
                raise OllamaUnavailableError(
                    f"Unable to reach Ollama model '{self.model}'. Start Ollama and run: ollama pull {self.model}"
                ) from exc

        for line in response.iter_lines():
            if not line:
                continue
            try:
                import json

                data = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            content = data.get("message", {}).get("content", "")
            if content:
                yield content


def build_messages(system_prompt: str, history: list[dict[str, str]], user_message: str) -> list[dict[str, str]]:
    """Create an Ollama chat message list from system prompt, memory, and user text."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return messages


def prompt_from_messages(messages: list[dict[str, str]]) -> str:
    """Debug-friendly prompt rendering."""
    return _messages_to_prompt(messages)


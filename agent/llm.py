"""Ollama LLM runtime helpers."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Iterable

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
        self.on_token: Callable[[str], None] | None = None
        logger.info("OllamaLLM init: model=%r base_url=%r", self.model, self.base_url)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        options: dict[str, Any] | None = None,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Generate a chat response (streaming or non-streaming)."""
        opts = {"temperature": temperature}
        if options:
            opts.update(options)

        if stream:
            full_content = []
            for chunk in self.stream(messages, temperature, options):
                full_content.append(chunk)
                if on_token:
                    on_token(chunk)
            return "".join(full_content)

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": opts,
                },
                timeout=300,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "").strip()
        except requests.RequestException:
            if "localhost" in self.base_url:
                fallback = self.base_url.replace("localhost", "127.0.0.1")
                logger.warning("Retrying Ollama request with IPv4 fallback: %s", fallback)
                response_fallback = requests.post(
                    f"{fallback}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": False,
                        "options": opts,
                    },
                    timeout=300,
                )
                response_fallback.raise_for_status()
                return response_fallback.json().get("message", {}).get("content", "").strip()
            raise

    def complete(
        self,
        prompt: str,
        temperature: float = 0.2,
        options: dict[str, Any] | None = None,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Generate a response from a single prompt."""
        return self.chat(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            options=options,
            stream=stream,
            on_token=on_token,
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        options: dict[str, Any] | None = None,
    ) -> Iterable[str]:
        """Yield response chunks from Ollama."""
        opts = {"temperature": temperature}
        if options:
            opts.update(options)

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "options": opts,
                },
                timeout=300,
                stream=True,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            if "localhost" in self.base_url:
                logger.warning("Ollama stream failed, retrying with IPv4 fallback")
                response = requests.post(
                    f"{self.base_url.replace('localhost', '127.0.0.1')}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": True,
                        "options": opts,
                    },
                    timeout=300,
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



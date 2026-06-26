"""Core behavior tests for the multi-mode agent."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agent.graph import MultiModeAgent
from agent.memory import ChatMemory
from agent.router import IntentRouter
from utils.chunking import chunk_text
from utils.document_loader import load_document


class FakeLLM:
    def __init__(self) -> None:
        self.chat_calls = 0
        self.complete_calls = 0
        self.on_token = None

    def chat(self, messages, temperature: float = 0.2, **kwargs) -> str:
        self.chat_calls += 1
        return "general answer"

    def complete(self, prompt: str, temperature: float = 0.2, **kwargs) -> str:
        self.complete_calls += 1
        return "general"


class FakeMemory:
    def __init__(self) -> None:
        self.saved: list[tuple[str, str, str]] = []

    def get_recent_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, str]]:
        return [{"role": "user", "content": "previous question"}]

    def get_context_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, str]]:
        return self.get_recent_messages(session_id, limit)

    def save_turn(self, session_id: str, user_message: str, assistant_message: str, *args, **kwargs) -> None:
        self.saved.append((session_id, user_message, assistant_message))


class FakeRouter:
    def __init__(self, route: str) -> None:
        self.route = route
        self.calls = 0

    def classify(self, user_message: str, history: list[dict[str, str]], *args, **kwargs) -> str:
        self.calls += 1
        return self.route


class FakeWebTool:
    def __init__(self) -> None:
        self.calls = 0

    def answer(self, query: str, history: list[dict[str, str]], **kwargs) -> tuple[str, list[str]]:
        self.calls += 1
        return "web answer", ["https://example.com"]


class FakeRAGTool:
    def __init__(self) -> None:
        self.calls = 0

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[str, list[str]]:
        self.calls += 1
        return "Source: policy.txt | Chunk: 0\nLeave policy text.", ["policy.txt"]


class CoreBehaviorTests(unittest.TestCase):
    def test_router_fallbacks_cover_required_modes(self) -> None:
        self.assertEqual(IntentRouter._fallback("Explain Artificial Intelligence"), "general")
        self.assertEqual(IntentRouter._fallback("Latest AI news today"), "web")
        self.assertEqual(IntentRouter._fallback("What is the leave policy in the uploaded document?", has_docs=True), "rag")

    def test_general_route_invokes_only_general_path(self) -> None:
        llm = FakeLLM()
        web = FakeWebTool()
        rag = FakeRAGTool()
        agent = MultiModeAgent(
            llm=llm,
            memory=FakeMemory(),
            web_tool=web,
            rag_tool=rag,
            router=FakeRouter("general"),
        )

        result = agent.invoke("session", "Explain AI")

        self.assertEqual(result["mode_used"], "GENERAL")
        self.assertEqual(llm.chat_calls, 1)
        self.assertEqual(web.calls, 0)
        self.assertEqual(rag.calls, 0)

    def test_web_route_invokes_only_web_path(self) -> None:
        llm = FakeLLM()
        web = FakeWebTool()
        rag = FakeRAGTool()
        agent = MultiModeAgent(
            llm=llm,
            memory=FakeMemory(),
            web_tool=web,
            rag_tool=rag,
            router=FakeRouter("web"),
        )

        result = agent.invoke("session", "Latest AI news")

        self.assertEqual(result["mode_used"], "WEB")
        self.assertEqual(result["sources_used"], ["https://example.com"])
        self.assertEqual(llm.chat_calls, 0)
        self.assertEqual(web.calls, 1)
        self.assertEqual(rag.calls, 0)

    def test_rag_route_invokes_only_rag_path(self) -> None:
        llm = FakeLLM()
        web = FakeWebTool()
        rag = FakeRAGTool()
        agent = MultiModeAgent(
            llm=llm,
            memory=FakeMemory(),
            web_tool=web,
            rag_tool=rag,
            router=FakeRouter("rag"),
        )

        result = agent.invoke("session", "What is the leave policy?")

        self.assertEqual(result["mode_used"], "RAG")
        self.assertEqual(result["sources_used"], ["policy.txt"])
        self.assertEqual(llm.chat_calls, 1)
        self.assertEqual(web.calls, 0)
        self.assertEqual(rag.calls, 1)

    def test_sqlite_memory_persists_recent_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = ChatMemory(Path(tmpdir) / "chat_memory.db")
            memory.save_turn("s1", "What is LangGraph?", "A stateful workflow framework.")
            messages = memory.get_recent_messages("s1")

        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("LangGraph", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "assistant")

    def test_memory_falls_back_to_previous_sessions_for_new_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = ChatMemory(Path(tmpdir) / "chat_memory.db")
            memory.save_turn("old-session", "What is LangGraph?", "A stateful workflow framework.")
            messages = memory.get_context_messages("new-session")

        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("What is LangGraph?", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "assistant")

    def test_txt_loader_and_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "policy.txt"
            path.write_text("Leave policy grants twenty days.", encoding="utf-8")
            text = load_document(path)
            chunks = chunk_text(text, chunk_size=20, chunk_overlap=5)

        self.assertIn("twenty days", text)
        self.assertGreaterEqual(len(chunks), 2)


if __name__ == "__main__":
    unittest.main()

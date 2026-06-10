"""Streamlit UI for the intelligent multi-mode conversational AI agent."""

from __future__ import annotations

import logging
import socket
from pathlib import Path
from uuid import uuid4

import requests
import streamlit as st

from agent.graph import MultiModeAgent
from agent.llm import OllamaLLM, OllamaUnavailableError
from agent.memory import ChatMemory
from agent.rag_tool import RAGTool
from config import settings
from utils.document_loader import SUPPORTED_EXTENSIONS


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def check_ollama() -> tuple[bool, str]:
    for candidate in (settings.ollama_base_url, settings.ollama_base_url.replace("localhost", "127.0.0.1")):
        try:
            response = requests.get(f"{candidate}/api/tags", timeout=5)
            response.raise_for_status()
            data = response.json()
            if any(m.get("name") == settings.ollama_model or m.get("model") == settings.ollama_model for m in data.get("models", [])):
                port = settings.ollama_base_url.split("://")[-1]
                return True, f"Ollama OK — {port} — {settings.ollama_model}"
            return False, f"Model '{settings.ollama_model}' not found in Ollama. Run: ollama pull {settings.ollama_model}"
        except Exception as exc:
            last_err = exc
            continue
    return False, f"Cannot reach Ollama at {settings.ollama_base_url} (tried IPv4 fallback too): {last_err}"


@st.cache_resource(show_spinner=False)
def get_memory() -> ChatMemory:
    return ChatMemory()


@st.cache_resource(show_spinner=False)
def get_rag_tool() -> RAGTool:
    return RAGTool()


@st.cache_resource(show_spinner=False)
def get_agent() -> MultiModeAgent:
    return MultiModeAgent(memory=get_memory(), rag_tool=get_rag_tool())


def initialize_session() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_mode" not in st.session_state:
        st.session_state.current_mode = "GENERAL"
    if "ollama_ok" not in st.session_state:
        st.session_state.ollama_ok = None


def messages_from_memory(memory: ChatMemory, session_id: str) -> list[dict[str, object]]:
    """Convert persisted turns into Streamlit chat messages."""
    messages: list[dict[str, object]] = []
    for item in memory.get_recent_messages(session_id, limit=50):
        messages.append({"role": item["role"], "content": item["content"]})
    return messages


def save_upload(uploaded_file) -> Path:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target = settings.upload_dir / safe_name
    target.write_bytes(uploaded_file.getbuffer())
    return target


def clear_uploaded_files() -> None:
    """Remove stored upload files without touching unrelated paths."""
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    for path in settings.upload_dir.iterdir():
        if path.is_file() and path.name != ".gitkeep":
            path.unlink()


def render_sidebar(agent: MultiModeAgent) -> None:
    with st.sidebar:
        st.markdown('<div class="sidebar-section"><div class="sidebar-header">📚 Knowledge Base</div></div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("📥 Ingest Documents", use_container_width=True, type="primary"):
            for uploaded_file in uploaded_files:
                try:
                    saved_path = save_upload(uploaded_file)
                    result = agent.rag_tool.ingest_file(saved_path)
                    st.success(f"✅ {result['source_file']}: {result['chunks']} chunks")
                except Exception as exc:
                    st.error(f"❌ {exc}")

        sources = agent.rag_tool.list_sources()
        st.markdown('<div class="sidebar-section"><div class="sidebar-header">📄 Uploaded Documents</div></div>', unsafe_allow_html=True)
        if sources:
            for source in sources:
                st.caption(f"📄 {source}")
        else:
            st.caption("No documents ingested yet.")

        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            try:
                agent.rag_tool.clear()
                clear_uploaded_files()
                st.success("Knowledge base cleared.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.markdown('<div class="sidebar-section"><div class="sidebar-header">💬 Session</div></div>', unsafe_allow_html=True)
        st.caption(f"Session: `{st.session_state.session_id[:12]}...`")
        
        mode_dot = '<span class="status-dot status-ok"></span>' if st.session_state.ollama_ok else '<span class="status-dot status-err"></span>'
        st.markdown(f"{mode_dot} **Current Mode:** {st.session_state.current_mode}", unsafe_allow_html=True)

        sessions = get_memory().list_sessions()
        previous_sessions = [s for s in sessions if s["session_id"] != st.session_state.session_id]
        if previous_sessions:
            st.markdown('<div class="sidebar-section"><div class="sidebar-header">🕐 Previous Chats</div></div>', unsafe_allow_html=True)
            for item in previous_sessions:
                st.markdown(f"""
                <div class="session-card">
                    <div style="font-weight:600; font-size:0.85rem; color:#1e293b;">{item['session_id'][:10]}...</div>
                    <div style="font-size:0.75rem; color:#64748b;">{item['turns']} turns • {item['last_seen'][:19].replace('T', ' ')}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Open", key=f"restore_{item['session_id']}", use_container_width=True):
                    st.session_state.session_id = item["session_id"]
                    st.session_state.messages = messages_from_memory(get_memory(), item["session_id"])
                    st.session_state.current_mode = "GENERAL"
                    st.rerun()
        else:
            st.caption("No previous sessions.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🆕 New Chat", use_container_width=True):
                st.session_state.session_id = str(uuid4())
                st.session_state.messages = []
                st.session_state.current_mode = "GENERAL"
                st.rerun()
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                get_memory().clear_session(st.session_state.session_id)
                st.session_state.messages = []
                st.session_state.current_mode = "GENERAL"
                st.rerun()


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            metadata = message.get("metadata", {})
            mode = metadata.get("mode_used", "")
            if mode and mode != "ERROR":
                css_class = f"mode-{mode.lower()}"
                st.markdown(f'<span class="mode-badge {css_class}">{mode}</span>', unsafe_allow_html=True)
            sources = metadata.get("sources_used", [])
            if sources:
                st.markdown("**Sources:**")
                for src in sources:
                    st.markdown(f'<a class="source-link" href="{src}" target="_blank">🔗 {src[:60]}{"..." if len(src) > 60 else ""}</a>', unsafe_allow_html=True)


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "


def main() -> None:
    st.set_page_config(page_title=settings.app_name, layout="wide")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }

    .hero-header {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #a855f7 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(79, 70, 229, 0.35);
        position: relative;
        overflow: hidden;
    }

    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 200px;
        height: 200px;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }

    .hero-title {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.8px;
        text-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }

    .hero-subtitle {
        color: rgba(255,255,255,0.9);
        font-size: 0.9rem;
        font-weight: 400;
        margin-top: 0.3rem;
        letter-spacing: 0.2px;
    }

    .mode-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.4rem;
    }

    .mode-general {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        color: #1e40af;
        border: 1px solid #93c5fd;
    }

    .mode-web {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        color: #92400e;
        border: 1px solid #fcd34d;
    }

    .mode-rag {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        color: #065f46;
        border: 1px solid #6ee7b7;
    }

    .mode-error {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        color: #991b1b;
        border: 1px solid #fca5a5;
    }

    .sidebar-section {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 12px;
        padding: 0.9rem;
        margin-bottom: 0.8rem;
        border: 1px solid #e2e8f0;
    }

    .sidebar-header {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #64748b;
        margin-bottom: 0.5rem;
    }

    .session-card {
        background: white;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.5rem;
        border: 1px solid #e2e8f0;
        transition: all 0.2s ease;
    }

    .session-card:hover {
        border-color: #4f46e5;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.2);
        transform: translateY(-1px);
    }

    .source-link {
        font-size: 0.78rem;
        color: #4f46e5;
        text-decoration: none;
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        margin-right: 0.3rem;
        margin-bottom: 0.3rem;
        display: inline-block;
        border: 1px solid #c7d2fe;
        transition: all 0.2s ease;
    }

    .source-link:hover {
        background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%);
        transform: translateY(-1px);
    }

    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }

    .status-ok {
        background: #10b981;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.5);
    }

    .status-err {
        background: #ef4444;
        box-shadow: 0 0 10px rgba(239, 68, 68, 0.5);
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }

    [data-testid="stChatInput"] {
        border: 2px solid #e2e8f0 !important;
        border-radius: 12px !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #4f46e5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1) !important;
    }

    .footer {
        text-align: center;
        color: #64748b;
        font-size: 0.75rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fafafa 0%, #f5f5f5 100%);
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }

    h1 {
        color: #1e293b;
    }
    </style>
    """, unsafe_allow_html=True)

    initialize_session()

    if st.session_state.ollama_ok is None:
        ok, msg = check_ollama()
        st.session_state.ollama_ok = ok
        if not ok:
            st.error(msg)
            st.session_state.ollama_last_error = msg
        else:
            st.toast(msg, icon="✅")

    agent = get_agent()
    render_sidebar(agent)

    st.markdown("""
    <div class="hero-header">
        <h1 class="hero-title">🤖 Intelligent Multi-Mode Agent</h1>
        <p class="hero-subtitle">General Knowledge • Web Search • Document Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    render_history()

    if st.session_state.get("ollama_last_error"):
        st.warning(st.session_state["ollama_last_error"])

    if st.session_state.messages:
        st.markdown('<div class="footer">Powered by LangGraph + Ollama + ChromaDB</div>', unsafe_allow_html=True)

    prompt = st.chat_input("Ask a question...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            with st.spinner("Thinking..."):
                result = agent.invoke(st.session_state.session_id, prompt)
            answer = result.get("answer", "I could not generate an answer.")
            placeholder.write_stream(stream_text(answer))
            st.session_state.current_mode = result.get("mode_used", "GENERAL")
            metadata = {
                "mode_used": st.session_state.current_mode,
                "sources_used": result.get("sources_used", []),
            }
            if result.get("error"):
                st.warning(result["error"])
        except Exception as exc:
            answer = f"Something went wrong: {exc}"
            metadata = {"mode_used": "ERROR", "sources_used": []}
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "metadata": metadata})


if __name__ == "__main__":
    main()

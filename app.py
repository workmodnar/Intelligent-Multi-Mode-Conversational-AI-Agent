"""Streamlit UI for the intelligent multi-mode conversational AI agent."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable
from uuid import uuid4

import requests
import streamlit as st

from agent.graph import MultiModeAgent
from agent.llm import OllamaUnavailableError
from agent.memory import ChatMemory
from agent.rag_tool import RAGTool
from config import settings
from utils.document_loader import SUPPORTED_EXTENSIONS


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def check_ollama() -> tuple[bool, str, str | None]:
    for candidate in (settings.ollama_base_url, settings.ollama_base_url.replace("localhost", "127.0.0.1")):
        try:
            response = requests.get(f"{candidate}/api/tags", timeout=5)
            response.raise_for_status()
            data = response.json()
            available_models = [m.get("name") for m in data.get("models", [])]
            available_models = [m for m in available_models if m]
            
            # Exact match
            if settings.ollama_model in available_models:
                port = settings.ollama_base_url.split("://")[-1]
                return True, f"Ollama OK — {port} — {settings.ollama_model}", settings.ollama_model
                
            # Prefix match (e.g. llama3:8b matches llama3:latest)
            config_prefix = settings.ollama_model.split(":")[0]
            for m in available_models:
                if ":" in m and m.split(":")[0] == config_prefix:
                    port = settings.ollama_base_url.split("://")[-1]
                    return True, f"Ollama OK — {port} — (Auto-matched {m})", m
            
            # Fallback to the first available model in Ollama if no match found
            if available_models:
                m = available_models[0]
                port = settings.ollama_base_url.split("://")[-1]
                return True, f"Ollama OK — {port} — (Fallback to {m})", m
            
            # Show list of available models to make configuration/debugging easy
            models_str = ", ".join(available_models) if available_models else "None"
            return False, f"Model '{settings.ollama_model}' not found in Ollama. Available: {models_str}. Run: ollama pull {settings.ollama_model}", None
        except Exception as exc:
            last_err = exc
            continue
    return False, f"Cannot reach Ollama at {settings.ollama_base_url} (tried IPv4 fallback too): {last_err}", None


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
        messages.append({
            "role": item["role"],
            "content": item["content"],
            "metadata": item.get("metadata", {"mode_used": "GENERAL", "sources_used": []})
        })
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
            try:
                path.unlink()
            except Exception as exc:
                logging.warning("Failed to delete file %s: %s", path, exc)


def render_sidebar(agent: MultiModeAgent) -> None:
    with st.sidebar:
        st.markdown('<div class="sidebar-section"><div class="sidebar-section-header">📚 Knowledge Base</div></div>', unsafe_allow_html=True)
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
        st.markdown('<div class="sidebar-section"><div class="sidebar-section-header">📄 Uploaded Documents</div></div>', unsafe_allow_html=True)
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

        st.markdown('<div class="sidebar-section"><div class="sidebar-section-header">⚙️ Response Mode</div></div>', unsafe_allow_html=True)
        st.selectbox(
            "Mode",
            options=["Auto (Smart Route)", "General Knowledge", "Web Search", "Document Intelligence (RAG)"],
            index=0,
            key="selected_mode",
            label_visibility="collapsed"
        )

        st.divider()
        st.markdown('<div class="sidebar-section"><div class="sidebar-section-header">💬 Session</div></div>', unsafe_allow_html=True)
        st.caption(f"Session: `{st.session_state.session_id[:12]}...`")
        
        mode_dot = '<span class="status-dot status-ok"></span>' if st.session_state.ollama_ok else '<span class="status-dot status-err"></span>'
        st.markdown(f"{mode_dot} **Current Mode:** {st.session_state.current_mode}", unsafe_allow_html=True)

        sessions = get_memory().list_sessions()
        previous_sessions = [s for s in sessions if s["session_id"] != st.session_state.session_id]
        if previous_sessions:
            st.markdown('<div class="sidebar-section"><div class="sidebar-section-header">🕐 Previous Chats</div></div>', unsafe_allow_html=True)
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
            if st.button("🗑️ Clear Chat", use_container_width=True):
                get_memory().clear_session(st.session_state.session_id)
                st.session_state.messages = []
                st.session_state.current_mode = "GENERAL"
                st.rerun()


def render_history() -> None:
    for message in st.session_state.messages:
        role = message["role"]
        avatar = "👤" if role == "user" else "✨"
        with st.chat_message(role, avatar=avatar):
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
                    if src.startswith("http://") or src.startswith("https://"):
                        st.markdown(f'<a class="source-link" href="{src}" target="_blank">🔗 {src[:60]}{"..." if len(src) > 60 else ""}</a>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<span class="source-link">📄 {src}</span>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title=settings.app_name, layout="wide")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

    * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Overall Page Layout */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1000px;
    }

    /* Immersive Hero Header */
    .hero-header {
        background: radial-gradient(circle at 0% 0%, #1e1b4b 0%, #0f172a 100%);
        padding: 2.5rem;
        border-radius: 24px;
        margin-bottom: 2.5rem;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3), 0 0 25px rgba(99, 102, 241, 0.1);
    }

    .hero-header::before {
        content: '';
        position: absolute;
        top: -40%;
        right: -10%;
        width: 350px;
        height: 350px;
        background: radial-gradient(circle, rgba(139, 92, 246, 0.15) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .hero-header::after {
        content: '';
        position: absolute;
        bottom: -30%;
        left: 10%;
        width: 250px;
        height: 250px;
        background: radial-gradient(circle, rgba(6, 182, 212, 0.12) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
        margin-top: 0.6rem;
        letter-spacing: 0.5px;
    }

    /* Sleek Sidebar custom styling */
    [data-testid="stSidebar"] {
        background: #090d16 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    .sidebar-section {
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(16px);
        border-radius: 16px;
        padding: 1.2rem;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.04);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }

    .sidebar-section-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #a5b4fc;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    /* Glowing Status Badge */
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
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.8);
    }

    .status-err {
        background: #f43f5e;
        box-shadow: 0 0 12px rgba(244, 63, 94, 0.8);
    }

    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.15); opacity: 0.6; }
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Chat Messages styling */
    [data-testid="stChatMessage"] {
        border-radius: 20px !important;
        padding: 1.2rem !important;
        margin-bottom: 1.2rem !important;
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        background: rgba(30, 41, 59, 0.25) !important;
        backdrop-filter: blur(8px);
        animation: fadeIn 0.4s ease-out;
        transition: border 0.3s ease, box-shadow 0.3s ease, transform 0.3s ease;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: rgba(99, 102, 241, 0.25) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15), 0 0 15px rgba(99, 102, 241, 0.05);
        transform: translateY(-2px);
    }

    /* Custom Mode Badges */
    .mode-badge {
        display: inline-block;
        padding: 0.3rem 0.9rem;
        border-radius: 30px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 0.75rem;
        margin-bottom: 0.4rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    .mode-general {
        background: rgba(59, 130, 246, 0.1);
        color: #60a5fa;
        border: 1px solid rgba(96, 165, 250, 0.4);
    }

    .mode-web {
        background: rgba(245, 158, 11, 0.1);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.4);
    }

    .mode-rag {
        background: rgba(16, 185, 129, 0.1);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.4);
    }

    .mode-error {
        background: rgba(239, 68, 68, 0.1);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.4);
    }

    /* Source Links */
    .source-link {
        font-size: 0.8rem;
        color: #818cf8;
        text-decoration: none;
        background: rgba(99, 102, 241, 0.08);
        padding: 0.35rem 0.85rem;
        border-radius: 10px;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        display: inline-block;
        border: 1px solid rgba(129, 140, 248, 0.2);
        transition: all 0.25s ease;
        font-weight: 500;
    }

    .source-link:hover {
        background: rgba(99, 102, 241, 0.18);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2);
        border-color: rgba(129, 140, 248, 0.4);
    }
    
    span.source-link {
        color: #cbd5e1;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        cursor: default;
    }
    
    span.source-link:hover {
        background: rgba(255, 255, 255, 0.04);
        transform: none;
        box-shadow: none;
        border-color: rgba(255, 255, 255, 0.08);
    }

    /* Premium Session Card items */
    .session-card {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: all 0.25s ease;
    }

    .session-card:hover {
        border-color: rgba(129, 140, 248, 0.4);
        box-shadow: 0 6px 18px rgba(129, 140, 248, 0.15);
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.04);
    }

    /* Glow Input Box */
    [data-testid="stChatInput"] {
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        transition: all 0.3s ease !important;
        background: rgba(15, 23, 42, 0.4) !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(99, 102, 241, 0.6) !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.15), 0 0 15px rgba(99, 102, 241, 0.15) !important;
    }

    /* Streamlit Button styles (Make them glassmorphic/sleek) */
    .stButton>button {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        background: rgba(255, 255, 255, 0.03) !important;
        transition: all 0.25s ease !important;
    }
    
    .stButton>button:hover {
        background: rgba(99, 102, 241, 0.15) !important;
        border-color: rgba(99, 102, 241, 0.4) !important;
        color: #a5b4fc !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.15);
    }
    
    .stButton>button[type="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3);
    }
    
    .stButton>button[type="primary"]:hover {
        background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
        color: white !important;
    }

    /* Premium Footer */
    .footer {
        text-align: center;
        color: #64748b;
        font-size: 0.8rem;
        margin-top: 4rem;
        padding-top: 1.5rem;
        border-top: 1px solid rgba(255, 255, 255, 0.04);
        letter-spacing: 0.8px;
        font-family: 'Space Grotesk', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

    initialize_session()

    if st.session_state.ollama_ok is None:
        ok, msg, matched_model = check_ollama()
        st.session_state.ollama_ok = ok
        if not ok:
            st.error(msg)
            st.session_state.ollama_last_error = msg
        else:
            st.toast(msg, icon="✅")
            if matched_model:
                st.session_state.ollama_matched_model = matched_model

    agent = get_agent()
    if st.session_state.get("ollama_matched_model"):
        matched = st.session_state["ollama_matched_model"]
        agent.llm.model = matched
        agent.router.llm.model = matched
        agent.web_tool.llm.model = matched

    render_sidebar(agent)

    st.markdown("""
    <div class="hero-header">
        <h1 class="hero-title">Intelligent Multi-Mode Agent</h1>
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
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="✨"):
        status_placeholder = st.empty()
        placeholder = st.empty()
        full_response = []
        
        def on_token(token: str) -> None:
            status_placeholder.empty()
            full_response.append(token)
            placeholder.markdown("".join(full_response) + "▌")

        try:
            status_placeholder.markdown("✨ *Routing and thinking...*")
            # Map selected_mode to force_mode
            mode_mapping = {
                "General Knowledge": "general",
                "Web Search": "web",
                "Document Intelligence (RAG)": "rag",
            }
            selected_mode = st.session_state.get("selected_mode", "Auto (Smart Route)")
            force_mode = mode_mapping.get(selected_mode)

            result = agent.invoke(
                st.session_state.session_id,
                prompt,
                on_token=on_token,
                force_mode=force_mode,
            )
            
            answer = result.get("answer", "I could not generate an answer.")
            status_placeholder.empty()
            placeholder.markdown(answer)
            
            st.session_state.current_mode = result.get("mode_used", "GENERAL")
            metadata = {
                "mode_used": st.session_state.current_mode,
                "sources_used": result.get("sources_used", []),
            }
            
            if st.session_state.current_mode and st.session_state.current_mode != "ERROR":
                css_class = f"mode-{st.session_state.current_mode.lower()}"
                st.markdown(f'<span class="mode-badge {css_class}">{st.session_state.current_mode}</span>', unsafe_allow_html=True)
                
            sources = metadata.get("sources_used", [])
            if sources:
                st.markdown("**Sources:**")
                for src in sources:
                    if src.startswith("http://") or src.startswith("https://"):
                        st.markdown(f'<a class="source-link" href="{src}" target="_blank">🔗 {src[:60]}{"..." if len(src) > 60 else ""}</a>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<span class="source-link">📄 {src}</span>', unsafe_allow_html=True)

            if result.get("error"):
                st.warning(result["error"])
        except Exception as exc:
            answer = f"Something went wrong: {exc}"
            metadata = {"mode_used": "ERROR", "sources_used": []}
            status_placeholder.empty()
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "metadata": metadata})


if __name__ == "__main__":
    main()

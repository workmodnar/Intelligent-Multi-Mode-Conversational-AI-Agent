"""Application configuration loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv(override=True)


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the conversational agent."""

    app_name: str = os.getenv("APP_NAME", "Intelligent Multi-Mode Conversational AI Agent")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3:8b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    sqlite_path: Path = Path(os.getenv("SQLITE_PATH", BASE_DIR / "database" / "chat_memory.db"))
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", BASE_DIR / "database" / "chroma_db"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads"))
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "3"))
    memory_limit: int = int(os.getenv("MEMORY_LIMIT", "8"))
    web_results: int = int(os.getenv("WEB_RESULTS", "3"))


settings = Settings()

"""Embedding function backed by Chroma's sentence-transformer adapter."""

from __future__ import annotations

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from config import settings


class BGEEmbeddingFunction(SentenceTransformerEmbeddingFunction):
    """Chroma-compatible embedding callable using bge-small-en-v1.5."""

    def __init__(self) -> None:
        super().__init__(model_name=settings.embedding_model, normalize_embeddings=True)

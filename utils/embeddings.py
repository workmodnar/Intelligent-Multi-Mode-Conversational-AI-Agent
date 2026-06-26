"""Embedding function backed by Chroma's sentence-transformer adapter."""

from __future__ import annotations

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from config import settings


class BGEEmbeddingFunction(SentenceTransformerEmbeddingFunction):
    """Chroma-compatible embedding callable using bge-small-en-v1.5."""

    def __init__(self) -> None:
        # Detect GPU/CUDA device
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        super().__init__(
            model_name=settings.embedding_model,
            device=device,
            normalize_embeddings=True
        )


_embedding_function_instance: BGEEmbeddingFunction | None = None


def get_embedding_function() -> BGEEmbeddingFunction:
    """Return a cached singleton instance of BGEEmbeddingFunction."""
    global _embedding_function_instance
    if _embedding_function_instance is None:
        _embedding_function_instance = BGEEmbeddingFunction()
    return _embedding_function_instance


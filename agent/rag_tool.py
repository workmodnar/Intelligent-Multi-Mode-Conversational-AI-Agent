"""ChromaDB-backed document retrieval and ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from uuid import uuid4

import chromadb

from config import settings
from utils.chunking import chunk_text
from utils.document_loader import load_document
from utils.embeddings import BGEEmbeddingFunction

logger = logging.getLogger(__name__)


class RAGTool:
    """Manage enterprise document knowledge base operations."""

    def __init__(self) -> None:
        settings.chroma_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            embedding_function=BGEEmbeddingFunction(),
            metadata={"description": "Uploaded enterprise knowledge base"},
        )

    def ingest_file(self, file_path: Path) -> dict[str, int | str]:
        """Parse, chunk, embed, and store a document."""
        text = load_document(file_path)
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"No readable text found in {file_path.name}.")

        upload_timestamp = datetime.now(timezone.utc).isoformat()
        ids = [f"{file_path.stem}-{uuid4()}-{idx}" for idx, _ in enumerate(chunks)]
        metadatas = [
            {
                "source_file": file_path.name,
                "chunk_id": idx,
                "upload_timestamp": upload_timestamp,
            }
            for idx, _ in enumerate(chunks)
        ]

        try:
            self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)
        except Exception:
            logger.exception("Chroma ingestion failed")
            raise RuntimeError("Unable to store document chunks in ChromaDB.")

        return {"source_file": file_path.name, "chunks": len(chunks)}

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[str, list[str]]:
        """Return concatenated relevant chunks and source filenames."""
        if self.collection.count() == 0:
            return "", []

        try:
            results = self.collection.query(query_texts=[query], n_results=top_k or settings.retrieval_top_k)
        except Exception:
            logger.exception("Chroma retrieval failed")
            raise RuntimeError("Document search is currently unavailable.")

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        if not documents:
            return "", []

        context_parts: list[str] = []
        sources: list[str] = []
        for document, metadata in zip(documents, metadatas):
            source = str(metadata.get("source_file", "uploaded document")) if metadata else "uploaded document"
            chunk_id = metadata.get("chunk_id", "?") if metadata else "?"
            context_parts.append(f"Source: {source} | Chunk: {chunk_id}\n{document}")
            if source not in sources:
                sources.append(source)
        return "\n\n---\n\n".join(context_parts), sources

    def list_sources(self) -> list[str]:
        """Return unique uploaded source names known to Chroma."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        sources = {
            str(metadata.get("source_file"))
            for metadata in data.get("metadatas", [])
            if metadata and metadata.get("source_file")
        }
        return sorted(sources)

    def clear(self) -> None:
        """Delete and recreate the knowledge base collection."""
        try:
            self.client.delete_collection(settings.chroma_collection)
        except Exception:
            logger.info("Collection did not exist while clearing knowledge base")
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            embedding_function=BGEEmbeddingFunction(),
        )

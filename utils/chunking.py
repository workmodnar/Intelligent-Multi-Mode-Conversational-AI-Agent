"""Text cleaning and chunking utilities."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, attempting to respect word/sentence boundaries."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = start + chunk_size
        if end >= n:
            end = n
        else:
            # Try to find a sentence/paragraph/word boundary in the last 20% of the chunk size
            search_start = max(start, end - int(chunk_size * 0.2))
            boundary = -1
            for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = cleaned.rfind(separator, search_start, end)
                if pos != -1:
                    boundary = pos + len(separator)
                    break
            if boundary != -1:
                end = boundary

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Advance start, ensuring we always make progress
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks



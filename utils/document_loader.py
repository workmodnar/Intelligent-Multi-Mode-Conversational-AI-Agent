"""Document parsers for supported upload types."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentLoadError(RuntimeError):
    """Raised when an uploaded document cannot be parsed."""


def load_document(path: Path) -> str:
    """Load text from PDF, DOCX, or TXT files."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix == ".docx":
            doc = Document(str(path))
            return "\n".join(paragraph.text for paragraph in doc.paragraphs)
        if suffix == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        raise DocumentLoadError(f"Could not parse {path.name}. The file may be corrupted or unsupported.") from exc

    raise DocumentLoadError(f"Unsupported file type: {suffix}. Upload PDF, DOCX, or TXT files.")


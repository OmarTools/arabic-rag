"""File to chunks to store, with embeddings when the model is available."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from .chunker import chunk_section
from .embedder import get_embedder
from .extract import ExtractError, extract
from .normalize import tokenize
from .store import add_document, find_document_by_hash

_INGEST_LOCK = threading.Lock()


def _to_chunks(sections, title: str) -> list[dict]:
    chunks: list[dict] = []
    for section in sections:
        for chunk in chunk_section(section.text, section.ref, title=title):
            chunk["tokens"] = tokenize(chunk["text"])
            if len(chunk["tokens"]) >= 2 or len(chunk["text"]) >= 40:
                chunks.append(chunk)
    return chunks


def ingest_bytes(data: bytes, filename: str, name: str | None = None) -> dict:
    """Extract, chunk, embed and store one file. Returns a summary dict."""
    if len(data) > 120 * 1024 * 1024:
        raise ValueError("File is larger than 120 MB.")

    digest = hashlib.sha256(data).hexdigest()
    existing = find_document_by_hash(digest)
    if existing:
        return {
            "doc_id": existing["id"],
            "name": existing["name"],
            "chunks": existing["chunks"],
            "chars": 0,
            "embedded": True,
            "duplicate": True,
            "notice": "هذا الملف موجود في المكتبة بالفعل.",
        }

    sections = extract(data, filename)
    if not sections:
        raise ExtractError("No text found in this file.")

    title = Path(filename).stem.strip() or filename
    chunks = _to_chunks(sections, title)
    if not chunks:
        raise ExtractError("This file did not produce any usable text.")

    with _INGEST_LOCK:
        embedder = get_embedder()
        notice = None
        vectors = None
        try:
            embedder.load()
            vectors = embedder.embed([chunk["text"] for chunk in chunks], kind="passage")
        except Exception as exc:  # model not downloaded, or ONNX failure
            notice = f"Stored without embeddings (BM25 only): {exc}"
        for index, chunk in enumerate(chunks):
            chunk["vec"] = vectors[index] if vectors is not None else None

        kind = Path(filename).suffix.lstrip(".").lower() or "text"
        summary = add_document(name or filename, kind, len(data), chunks, digest=digest)

    summary["embedded"] = vectors is not None
    summary["notice"] = notice
    summary["duplicate"] = False
    return summary


def ingest_path(path: str | Path) -> dict:
    path = Path(path)
    return ingest_bytes(path.read_bytes(), path.name)


def ingest_text(text: str, title: str = "ملاحظة") -> dict:
    if not text.strip():
        raise ValueError("The text is empty.")
    return ingest_bytes(text.encode("utf-8"), f"{title}.txt", name=title)

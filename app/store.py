"""SQLite store with hybrid search: dense cosine + BM25, fused with RRF.

One file on disk, no server. Vectors are held in RAM as a float32 matrix, which
is fast and exact for the tens of thousands of chunks a personal library has.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _data_dir() -> Path:
    """Keep the library on disk. The single-file build uses the home folder,
    because its own folder is temporary and removed when the app closes."""
    override = os.environ.get("RAG_DATA_DIR")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path.home() / ".arabic-rag" / "data"
    return Path(__file__).resolve().parent.parent / "data"


DATA_DIR = _data_dir()
DB_PATH = DATA_DIR / "rag.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT,
    size INTEGER,
    chars INTEGER,
    sections INTEGER,
    chunks INTEGER,
    added TEXT,
    sha256 TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    ord INTEGER,
    ref TEXT,
    heading TEXT,
    text TEXT,
    tokens TEXT,
    vec BLOB
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""

_STATE_LOCK = threading.RLock()
_VERSION = 0
_CACHE: dict = {}
_READY = False

RRF_K = 60


def _connect() -> sqlite3.Connection:
    global _READY
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    if not _READY:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(_SCHEMA)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(documents)")}
        if "sha256" not in columns:  # older database file
            connection.execute("ALTER TABLE documents ADD COLUMN sha256 TEXT")
        _READY = True
    return connection


# --------------------------------------------------------------------------
# writes
# --------------------------------------------------------------------------


def find_document_by_hash(digest: str) -> dict | None:
    """Return an already indexed document with the same file content."""
    if not digest:
        return None
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT id, name, chunks FROM documents WHERE sha256=? LIMIT 1", (digest,)
        ).fetchone()
    finally:
        connection.close()
    return dict(row) if row else None


def add_document(name: str, kind: str, size: int, chunks: list[dict], digest: str = "") -> dict:
    """Insert a document and its chunks. Each chunk: text, ref, heading, tokens, vec."""
    global _VERSION
    with _STATE_LOCK:
        connection = _connect()
        try:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            total_chars = sum(len(chunk["text"]) for chunk in chunks)
            cursor = connection.execute(
                "INSERT INTO documents(name, kind, size, chars, sections, chunks, added, sha256)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    name,
                    kind,
                    size,
                    total_chars,
                    len({chunk.get("ref", "") for chunk in chunks}),
                    len(chunks),
                    now,
                    digest,
                ),
            )
            doc_id = int(cursor.lastrowid)
            rows = []
            for order, chunk in enumerate(chunks):
                vector = chunk.get("vec")
                blob = np.asarray(vector, dtype=np.float32).tobytes() if vector is not None else None
                rows.append(
                    (
                        doc_id,
                        order,
                        chunk.get("ref", ""),
                        chunk.get("heading", ""),
                        chunk["text"],
                        json.dumps(chunk.get("tokens", []), ensure_ascii=False),
                        blob,
                    )
                )
            connection.executemany(
                "INSERT INTO chunks(doc_id, ord, ref, heading, text, tokens, vec) VALUES (?,?,?,?,?,?,?)",
                rows,
            )
            connection.commit()
        finally:
            connection.close()
        _VERSION += 1
        return {"doc_id": doc_id, "chunks": len(chunks), "chars": total_chars, "name": name}


def delete_document(doc_id: int) -> bool:
    global _VERSION
    with _STATE_LOCK:
        connection = _connect()
        try:
            cursor = connection.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            connection.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            connection.commit()
            deleted = cursor.rowcount > 0
        finally:
            connection.close()
        if deleted:
            _VERSION += 1
        return deleted


def clear_all() -> None:
    global _VERSION
    with _STATE_LOCK:
        connection = _connect()
        try:
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM documents")
            connection.commit()
        finally:
            connection.close()
        _VERSION += 1


# --------------------------------------------------------------------------
# index cache
# --------------------------------------------------------------------------


def _build_index() -> dict:
    connection = _connect()
    try:
        doc_names = {row["id"]: row["name"] for row in connection.execute("SELECT id, name FROM documents")}
        rows = connection.execute(
            "SELECT id, doc_id, ref, heading, text, tokens, vec FROM chunks ORDER BY id"
        ).fetchall()
    finally:
        connection.close()

    ids: list[int] = []
    meta: list[dict] = []
    tokens: list[list[str]] = []
    vectors: list[np.ndarray] = []
    dim = None

    for row in rows:
        vec = None
        if row["vec"]:
            raw = np.frombuffer(row["vec"], dtype=np.float32)
            if raw.size:
                vec = raw
                dim = raw.size
        ids.append(row["id"])
        meta.append(
            {
                "id": row["id"],
                "doc_id": row["doc_id"],
                "doc": doc_names.get(row["doc_id"], "?"),
                "ref": row["ref"] or "",
                "heading": row["heading"] or "",
                "text": row["text"],
            }
        )
        tokens.append(json.loads(row["tokens"] or "[]"))
        vectors.append(vec if vec is not None else np.zeros(dim or 384, dtype=np.float32))

    postings: dict[str, list[tuple[int, int]]] = {}
    lengths = np.zeros(len(ids), dtype=np.float32)
    for position, words in enumerate(tokens):
        lengths[position] = len(words)
        counts: dict[str, int] = {}
        for word in words:
            counts[word] = counts.get(word, 0) + 1
        for word, count in counts.items():
            postings.setdefault(word, []).append((position, count))

    has_dense = dim is not None and any(v.any() for v in vectors)
    matrix = np.vstack(vectors).astype(np.float32) if vectors and has_dense else np.zeros((0, dim or 384), dtype=np.float32)

    return {
        "version": _VERSION,
        "ids": ids,
        "meta": meta,
        "postings": postings,
        "lengths": lengths,
        "avgdl": float(lengths.mean()) if len(lengths) else 0.0,
        "vectors": matrix,
        "has_dense": bool(has_dense),
    }


def _index() -> dict:
    with _STATE_LOCK:
        if _CACHE.get("version") != _VERSION:
            _CACHE.clear()
            _CACHE.update(_build_index())
        return _CACHE


# --------------------------------------------------------------------------
# search
# --------------------------------------------------------------------------


def _bm25(index: dict, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    count = len(index["ids"])
    scores = np.zeros(count, dtype=np.float32)
    if not count or not query_tokens:
        return scores
    avgdl = index["avgdl"] or 1.0
    lengths = index["lengths"]
    for word in dict.fromkeys(query_tokens):
        posting = index["postings"].get(word)
        if not posting:
            continue
        idf = np.log(1 + (count - len(posting) + 0.5) / (len(posting) + 0.5))
        for position, tf in posting:
            denominator = tf + k1 * (1 - b + b * lengths[position] / avgdl)
            scores[position] += idf * (tf * (k1 + 1)) / denominator
    return scores


def _dense(index: dict, query_vector: np.ndarray) -> np.ndarray:
    if not index["has_dense"]:
        return np.zeros(len(index["ids"]), dtype=np.float32)
    return index["vectors"] @ query_vector.astype(np.float32)


def search(
    query: str,
    k: int = 6,
    pool: int = 20,
    use_dense: bool = True,
    doc_ids: list[int] | None = None,
) -> list[dict]:
    """Hybrid search with reciprocal rank fusion. Returns the best k chunks.

    Pass doc_ids to search inside some documents only.
    """
    from .embedder import get_embedder
    from .normalize import normalize, tokenize

    index = _index()
    count = len(index["ids"])
    if not count:
        return []

    allowed = None
    if doc_ids:
        wanted = {int(item) for item in doc_ids}
        allowed = np.array([m["doc_id"] in wanted for m in index["meta"]], dtype=bool)
        if not allowed.any():
            return []

    bm_scores = _bm25(index, tokenize(query))

    dense_scores = None
    embedder = get_embedder()
    if use_dense and embedder.ready:
        try:
            dense_scores = _dense(index, embedder.embed([normalize(query)], kind="query")[0])
        except Exception:
            dense_scores = None

    fused: dict[int, float] = {}

    def add_ranks(scores: np.ndarray | None) -> None:
        if scores is None or not scores.size:
            return
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        top = np.argsort(-scores)[:pool]
        for rank, position in enumerate(top, 1):
            if scores[position] <= 0:
                continue
            fused[int(position)] = fused.get(int(position), 0.0) + 1.0 / (RRF_K + rank)

    add_ranks(bm_scores)
    add_ranks(dense_scores)

    if not fused:
        return []

    ordered = sorted(fused.items(), key=lambda item: -item[1])[: max(1, k)]
    results: list[dict] = []
    for position, score in ordered:
        item = dict(index["meta"][position])
        item["score"] = round(float(score), 6)
        item["bm25"] = round(float(bm_scores[position]), 4) if bm_scores.size else 0.0
        item["dense"] = round(float(dense_scores[position]), 4) if dense_scores is not None else None
        results.append(item)
    return results


# --------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------


def list_documents() -> list[dict]:
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT id, name, kind, size, chars, sections, chunks, added FROM documents ORDER BY id DESC"
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


def stats() -> dict:
    connection = _connect()
    try:
        documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        connection.close()
    index = _index()
    return {
        "documents": documents,
        "chunks": chunks,
        "dense_chunks": int(len(index["vectors"])) if index["has_dense"] else 0,
        "db": str(DB_PATH),
    }

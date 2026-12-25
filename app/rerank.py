"""Reorder the passages after the hybrid search.

Two modes, both on the CPU:

- ``fast``  no download, runs in a few milliseconds. A word-coverage score:
  how many question words the passage holds, how many of them appear next to
  each other, and the fusion score from the store.
- ``model`` a real cross-encoder (BAAI bge-reranker-base, int8 ONNX, about
  279 MB, multilingual so Arabic works). It downloads only when you ask for it
  in Settings. If the files are missing the search falls back to ``fast``.

Either mode improves precision: the search pool is wide, the reranker is the
step that decides which passages reach the model first.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from . import settings
from .normalize import normalize, tokenize

REPO = os.environ.get("RAG_RERANK_REPO", "Xenova/bge-reranker-base")
ROOT = Path(os.environ.get("RAG_MODEL_DIR") or (Path.home() / ".arabic-rag" / "models")) / "reranker"
ONNX_PATH = ROOT / "onnx" / "model_quantized.onnx"
TOKENIZER_PATH = ROOT / "tokenizer.json"
MAX_LEN = 512

DOWNLOAD_FILES = [
    "onnx/model_quantized.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "special_tokens_map.json",
]

MODES = {
    "off": "بلا إعادة ترتيب — أسرع",
    "fast": "سريع بلا تنزيل — تغطية الكلمات (موصى به)",
    "model": "نموذج ترتيب أدق — تنزيل نحو 279 ميغابايت",
}


def available() -> bool:
    """True when the cross-encoder files are on disk."""
    return ONNX_PATH.exists() and TOKENIZER_PATH.exists()


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------


def download(report=None) -> Path:
    """Fetch the cross-encoder files. report(percent, message) is optional."""
    from huggingface_hub import hf_hub_download

    ROOT.mkdir(parents=True, exist_ok=True)
    total = len(DOWNLOAD_FILES)
    for index, remote in enumerate(DOWNLOAD_FILES, 1):
        target = ROOT / remote
        if report:
            report(
                (index - 1) / total * 100,
                f"تنزيل نموذج الترتيب… {remote.split('/')[-1]} ({index}/{total})",
            )
        if target.exists() and target.stat().st_size > 1024:
            continue
        hf_hub_download(repo_id=REPO, filename=remote, local_dir=str(ROOT))
    if report:
        report(100, "نموذج الترتيب جاهز.")
    if not available():
        raise RuntimeError("لم يكتمل تنزيل نموذج الترتيب. تحقق من الاتصال.")
    return ROOT


# --------------------------------------------------------------------------
# lexical reranker
# --------------------------------------------------------------------------


def fast_scores(question: str, hits: list[dict]) -> list[float]:
    """Cheap relevance score from word coverage, adjacency and the fusion score."""
    words = list(dict.fromkeys(tokenize(question)))
    if not words or not hits:
        return [0.0] * len(hits)

    pairs = list(zip(words, words[1:]))
    fused = [float(hit.get("score") or 0.0) for hit in hits]
    top = max(fused) if fused else 0.0

    scores: list[float] = []
    for hit in hits:
        text = (hit.get("text") or "")[:1600]
        seen = set(tokenize(text))
        coverage = sum(1 for word in words if word in seen) / len(words)
        if pairs:
            flat = normalize(text)
            adjacency = sum(1 for a, b in pairs if f"{a} {b}" in flat) / len(pairs)
        else:
            adjacency = 0.0
        share = (float(hit.get("score") or 0.0) / top) if top else 0.0
        scores.append(0.55 * coverage + 0.25 * adjacency + 0.20 * share)
    return scores


# --------------------------------------------------------------------------
# cross-encoder
# --------------------------------------------------------------------------


class CrossEncoder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._inputs: set[str] = set()
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not available():
                raise FileNotFoundError(
                    "Reranker model is not downloaded. Open Settings and press download."
                )
            import onnxruntime as ort
            from tokenizers import Tokenizer

            from .hardware import onnx_providers

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(ONNX_PATH), sess_options=options, providers=onnx_providers(ort)
            )
            tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
            tokenizer.enable_truncation(max_length=MAX_LEN)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            self._tokenizer = tokenizer
            self._inputs = {item.name for item in self._session.get_inputs()}

    def scores(self, question: str, texts: list[str], batch_size: int = 4) -> list[float]:
        self.load()
        out: list[float] = []
        for start in range(0, len(texts), batch_size):
            batch = [(question, (text or " ")[:2000]) for text in texts[start : start + batch_size]]
            encodings = self._tokenizer.encode_batch(batch)
            ids = np.array([item.ids for item in encodings], dtype=np.int64)
            mask = np.array([item.attention_mask for item in encodings], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            logits = np.asarray(self._session.run(None, feed)[0], dtype=np.float32)
            out.extend(float(value) for value in logits.reshape(len(batch), -1)[:, 0])
        return out


_ENCODER: CrossEncoder | None = None
_ENCODER_LOCK = threading.Lock()


def _encoder() -> CrossEncoder:
    global _ENCODER
    with _ENCODER_LOCK:
        if _ENCODER is None:
            _ENCODER = CrossEncoder()
    return _ENCODER


def reset() -> None:
    """Drop the loaded session, so the next call reloads it on the chosen device."""
    global _ENCODER
    with _ENCODER_LOCK:
        _ENCODER = None


# --------------------------------------------------------------------------
# public
# --------------------------------------------------------------------------


def _apply(hits: list[dict], scores: list[float], mode: str) -> list[dict]:
    ranked: list[dict] = []
    order = sorted(range(len(hits)), key=lambda index: -scores[index])
    for position in order:
        item = dict(hits[position])
        item["rerank"] = round(float(scores[position]), 4)
        ranked.append(item)
    return ranked


def rerank(question: str, hits: list[dict], mode: str | None = None) -> list[dict]:
    """Return the same passages in a better order. Never raises."""
    if not hits:
        return hits
    mode = mode or settings.get()["reranker"]

    if mode == "model":
        try:
            scores = _encoder().scores(question, [hit.get("text") or "" for hit in hits])
            return _apply(hits, scores, "model")
        except Exception:
            pass  # no download or a broken file: the cheap score still helps
    if mode == "off":
        return hits
    return _apply(hits, fast_scores(question, hits), "fast")


def status() -> dict:
    encoder = _ENCODER
    return {
        "mode": settings.get()["reranker"],
        "modes": MODES,
        "model_ready": available(),
        "model_loaded": bool(encoder and encoder.ready),
        "path": str(ROOT),
        "error": encoder.error if encoder else None,
    }

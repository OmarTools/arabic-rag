"""Small multilingual embedder on ONNX (multilingual-e5-small, 118M, 384-d).

Runs on the CPU with int8 weights: about 120 MB of disk and about 150 MB of RAM.
E5 models need the "query: " / "passage: " prefixes, so every call adds them.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

REPO = os.environ.get("RAG_EMBED_REPO", "Xenova/multilingual-e5-small")
MODEL_DIR = Path(os.environ.get("RAG_MODEL_DIR") or (Path.home() / ".arabic-rag" / "models")) / "e5-small"
ONNX_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
MAX_LEN = 512

DOWNLOAD_FILES = [
    "onnx/model_quantized.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "special_tokens_map.json",
]


def download(report=None) -> Path:
    """Download the embedder files (about 120 MB) into the model folder.

    report(percent, message) is optional and only feeds a progress bar.
    """
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    total = len(DOWNLOAD_FILES)
    for index, remote in enumerate(DOWNLOAD_FILES, 1):
        target = MODEL_DIR / remote
        if report:
            report(
                (index - 1) / total * 100,
                f"تنزيل نموذج البحث… {remote.split('/')[-1]} ({index}/{total})",
            )
        if target.exists() and target.stat().st_size > 1024:
            continue
        try:
            hf_hub_download(repo_id=REPO, filename=remote, local_dir=str(MODEL_DIR))
        except Exception:
            if remote.endswith("model_quantized.onnx") or remote == "tokenizer.json":
                raise
    if report:
        report(100, "نموذج البحث جاهز.")
    return MODEL_DIR


class Embedder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._dim: int | None = None
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def dim(self) -> int | None:
        return self._dim

    def load(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not ONNX_PATH.exists() or not TOKENIZER_PATH.exists():
                raise FileNotFoundError(
                    "Embedding model is not downloaded yet. Run: python -m app.setup_models"
                )
            import onnxruntime as ort
            from tokenizers import Tokenizer

            from .hardware import onnx_providers

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(ONNX_PATH), sess_options=options, providers=onnx_providers(ort)
            )
            tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
            tokenizer.enable_truncation(max_length=MAX_LEN)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            self._input_names = {i.name for i in session.get_inputs()}
            self._dim = int(session.get_outputs()[0].shape[-1])
            self._tokenizer = tokenizer
            self._session = session

    def embed(self, texts: list[str], kind: str = "passage", batch_size: int = 8) -> np.ndarray:
        """Embed texts. kind is "query" or "passage" (the prefix differs)."""
        self.load()
        prefix = "query: " if kind == "query" else "passage: "
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + (text or " ") for text in texts[start : start + batch_size]]
            encodings = self._tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            output = self._session.run(None, feed)[0]
            mask_f = mask[..., None].astype(np.float32)
            pooled = (output * mask_f).sum(axis=1) / np.clip(mask_f.sum(axis=1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            vectors.append(pooled.astype(np.float32))
        return np.vstack(vectors) if vectors else np.zeros((0, self._dim or 384), dtype=np.float32)


_EMBEDDER: Embedder | None = None
_EMBEDDER_LOCK = threading.Lock()


def get_embedder() -> Embedder:
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            _EMBEDDER = Embedder()
    return _EMBEDDER


def reset() -> None:
    """Drop the loaded session, so the next call reloads it on the chosen device."""
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        _EMBEDDER = None


def warm() -> None:
    """Try to load the model in the background; ignore a missing download."""
    embedder = get_embedder()
    try:
        embedder.load()
    except Exception as exc:
        embedder.error = str(exc)


def status() -> dict:
    embedder = get_embedder()
    try:
        from .hardware import effective_device

        device = effective_device()
    except Exception:
        device = "cpu"
    return {
        "ready": embedder.ready,
        "model": REPO,
        "dim": embedder.dim,
        "path": str(MODEL_DIR),
        "error": embedder.error,
        "device": device,
    }

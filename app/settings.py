"""User settings in one JSON file, changed from the Settings dialog in the page.

Everything has a safe default, so a missing or broken file never stops the app.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

PATH = Path(
    os.environ.get("RAG_SETTINGS_FILE") or (Path.home() / ".arabic-rag" / "settings.json")
)

DEFAULTS = {
    "reranker": "fast",  # off | fast | model
    "top_k": 6,  # passages sent to the model
    "expand": True,  # rewrite the question into extra search wordings
    "llm_tier": "fast",  # key from ollama_setup.MODELS
    "llm_model": "",  # exact model name, empty means pick one
    "num_ctx": 4096,  # context window for the local model
    "num_thread": 0,  # CPU threads for the model, 0 means auto
    "device": "auto",  # auto | gpu | cpu
}

DEVICES = ("auto", "gpu", "cpu")

RERANKERS = ("off", "fast", "model")
NUM_CTX_CHOICES = (2048, 4096, 8192, 8192 * 2, 8192 * 4)
NUM_CTX_MIN, NUM_CTX_MAX = 1024, 32768

_LOCK = threading.RLock()
_CACHE: dict | None = None


def _tiers() -> dict:
    try:
        from .ollama_setup import MODELS

        return MODELS
    except Exception:
        return {}


def _clean(raw: dict, base: dict) -> dict:
    """Keep only known keys and values the app can use."""
    out = dict(base)

    value = raw.get("reranker", out["reranker"])
    if isinstance(value, str) and value in RERANKERS:
        out["reranker"] = value

    value = raw.get("top_k", out["top_k"])
    if isinstance(value, (int, float)):
        out["top_k"] = max(1, min(int(value), 12))

    value = raw.get("expand", out["expand"])
    if isinstance(value, bool):
        out["expand"] = value

    value = raw.get("llm_model", out["llm_model"])
    if isinstance(value, str):
        out["llm_model"] = value.strip()[:80]

    value = raw.get("llm_tier", out["llm_tier"])
    if isinstance(value, str) and value.strip():
        tiers = _tiers()
        if not tiers or value.strip() in tiers:
            out["llm_tier"] = value.strip()[:60]

    value = raw.get("num_ctx", out["num_ctx"])
    if isinstance(value, (int, float)):
        out["num_ctx"] = max(NUM_CTX_MIN, min(int(value), NUM_CTX_MAX))

    value = raw.get("num_thread", out["num_thread"])
    if isinstance(value, (int, float)):
        out["num_thread"] = max(0, min(int(value), 64))

    value = raw.get("device", out["device"])
    if isinstance(value, str) and value in DEVICES:
        out["device"] = value

    return out


def _read() -> dict:
    if not PATH.exists():
        return dict(DEFAULTS)
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:
        return dict(DEFAULTS)
    if not isinstance(data, dict):
        return dict(DEFAULTS)
    return _clean(data, DEFAULTS)


def get() -> dict:
    """Current settings, read once and cached."""
    global _CACHE
    with _LOCK:
        if _CACHE is None:
            _CACHE = _read()
        return dict(_CACHE)


def update(patch: dict) -> dict:
    """Merge a partial change, save it, and return the whole settings."""
    global _CACHE
    with _LOCK:
        current = _CACHE if _CACHE is not None else _read()
        merged = _clean(patch or {}, current)
        _CACHE = merged
        try:
            PATH.parent.mkdir(parents=True, exist_ok=True)
            PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
        return dict(merged)


def reset() -> dict:
    return update(dict(DEFAULTS))

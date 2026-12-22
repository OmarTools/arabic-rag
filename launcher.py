"""One-file launcher for the local Arabic RAG assistant.

Double-click the built arabic-rag.exe. It downloads the small search model on
first run, starts the local server on http://127.0.0.1:8077, and opens the page
in the default browser.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.request
import webbrowser

HOST = "127.0.0.1"
PORT = int(os.environ.get("RAG_PORT", "8077"))
URL = f"http://{HOST}:{PORT}"


def _safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except Exception:
        pass


def _ensure_embedder() -> None:
    """Download the search model (about 120 MB) on the first run."""
    try:
        from app.embedder import ONNX_PATH, TOKENIZER_PATH, download
    except Exception as exc:
        _safe_print(f"Could not load the app modules: {exc}")
        return
    if ONNX_PATH.exists() and TOKENIZER_PATH.exists():
        return

    _safe_print("First run: download the search model (about 120 MB). Please wait...")

    def report(percent: float, _message: str) -> None:
        _safe_print(f"  {percent:5.1f}%")

    try:
        download(report=report)
    except Exception as exc:
        _safe_print(f"Model download failed: {exc}")
        _safe_print("The app still starts. Open Settings in the page to try again.")


def _open_browser() -> None:
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{URL}/api/status", timeout=1):
                break
        except Exception:
            time.sleep(0.4)
    try:
        webbrowser.open(URL)
    except Exception:
        pass


def main() -> None:
    _ensure_embedder()
    _safe_print(f"Starting Arabic RAG on {URL}")
    _safe_print("Keep this window open. Close it to stop the app.")
    threading.Thread(target=_open_browser, daemon=True).start()

    import uvicorn

    from app.server import app

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()

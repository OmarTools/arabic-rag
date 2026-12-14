"""Download the local models.

    python -m app.setup_models            # embedder only, about 120 MB
    python -m app.setup_models --whisper  # embedder + Arabic speech model
    python -m app.setup_models --all      # same as --whisper
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the small local models.")
    parser.add_argument("--whisper", action="store_true", help="also download the speech model")
    parser.add_argument("--all", action="store_true", help="same as --whisper")
    parser.add_argument("--size", default=os.environ.get("RAG_WHISPER_MODEL", "small"), help="whisper size")
    args = parser.parse_args()

    from .embedder import MODEL_DIR, ONNX_PATH, REPO, download

    print(f"Embedder: {REPO} -> {MODEL_DIR}")
    try:
        download()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print("Check your internet connection and try again.", file=sys.stderr)
        return 1
    if not ONNX_PATH.exists():
        print("The ONNX file is missing after download.", file=sys.stderr)
        return 1
    print(f"Ready. {ONNX_PATH.stat().st_size / 1e6:.0f} MB on disk.")

    if args.whisper or args.all:
        from faster_whisper import WhisperModel

        print(f"Speech model: faster-whisper {args.size} (Arabic)")
        WhisperModel(args.size, device="cpu", compute_type="int8")
        print("Audio transcription is ready.")

    print("\nNow start the app:  python -m app.server")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

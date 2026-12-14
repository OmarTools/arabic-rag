"""Download and start Ollama, then pull a model, from the terminal.

    python -m app.setup_ollama
    python -m app.setup_ollama --model qwen2.5:3b
"""

from __future__ import annotations

import argparse
import time

from . import ollama_setup


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up a local Ollama model for the assistant.")
    parser.add_argument("--model", default=ollama_setup.DEFAULT_MODEL, help="model to pull")
    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"Space free: {ollama_setup.free_gb():.1f} GB")
    ollama_setup.start_setup(args.model)

    last = ""
    while ollama_setup.is_running():
        current = ollama_setup.state()
        line = f"[{current['percent']:5.1f}%] {current['message']}"
        if line != last:
            print(line, flush=True)
            last = line
        time.sleep(0.7)

    final = ollama_setup.state()
    if final["stage"] == "ready":
        print("Ready. Start the app with: python -m app.server")
        return 0
    print(f"Failed: {final['error'] or final['message']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

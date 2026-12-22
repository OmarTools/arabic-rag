"""Build the single-file Windows program: dist/arabic-rag.exe.

    python tools/build_exe.py

The program bundles Python, the app, the web page and the libraries, including
speech-to-text (faster-whisper). Models download on the first run into
~/.arabic-rag: the search model (about 120 MB) at start, the speech model
(about 480 MB) when you first add an audio file.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_icon() -> Path | None:
    """Turn web/logo.png into web/icon.ico for the .exe icon."""
    source = ROOT / "web" / "logo.png"
    target = ROOT / "web" / "icon.ico"
    if not source.exists():
        return None
    from PIL import Image

    image = Image.open(source).convert("RGBA")
    image.save(target, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return target


def main() -> int:
    icon = make_icon()
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        "arabic-rag",
        "--add-data",
        f"{ROOT / 'web'};web",
        "--add-data",
        f"{ROOT / 'tools' / 'win_ocr.ps1'};tools",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "h11",
        "--collect-submodules",
        "uvicorn",
        "--collect-submodules",
        "huggingface_hub",
        "--collect-all",
        "faster_whisper",
        "--collect-binaries",
        "ctranslate2",
        "--hidden-import",
        "ctranslate2",
        "--collect-binaries",
        "av",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "transformers",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "onnxruntime.tools",
    ]
    if icon:
        command += ["--icon", str(icon)]
    command.append(str(ROOT / "launcher.py"))

    print("Building...")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        return result.returncode
    exe = ROOT / "dist" / "arabic-rag.exe"
    print(f"Done: {exe} ({exe.stat().st_size / 1e6:.0f} MB)" if exe.exists() else "Build failed: exe not found.")
    return 0 if exe.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())

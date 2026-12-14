"""Image OCR with the OCR engine that is already in Windows.

No extra download: Windows.Media.Ocr reads Arabic when the Arabic language pack
is installed. On other systems, OCR is reported as unavailable.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "win_ocr.ps1"


class OcrUnavailable(Exception):
    pass


def _fix_rtl_lines(text: str) -> str:
    """Windows OCR returns Arabic lines with the words in visual order, which is
    the reverse of reading order. Put them back."""
    lines = []
    for line in text.splitlines():
        words = line.split()
        arabic = sum(1 for ch in line if "\u0600" <= ch <= "\u06ff")
        if len(words) > 1 and arabic > len(line) * 0.3:
            line = " ".join(reversed(words))
        lines.append(line)
    return "\n".join(lines)


def _prepare_png(data: bytes, max_side: int = 4000) -> bytes:
    """Convert any image to PNG and keep it under the OCR size limit."""
    try:
        from PIL import Image
    except ImportError:
        return data
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        if max(image.size) > max_side:
            ratio = max_side / max(image.size)
            image = image.resize((int(image.width * ratio), int(image.height * ratio)))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def available() -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Image OCR works on Windows only. Paste the text instead."
    if not _SCRIPT.exists():
        return False, "OCR helper script is missing."
    return True, ""


def ocr_image(data: bytes, language: str = "ar-SA") -> str:
    ok, reason = available()
    if not ok:
        raise OcrUnavailable(reason)

    workdir = Path(tempfile.mkdtemp(prefix="rag-ocr-"))
    image_path = workdir / "page.png"
    out_path = workdir / "page.txt"
    try:
        image_path.write_bytes(_prepare_png(data))
        exe = shutil.which("powershell") or "powershell.exe"
        result = subprocess.run(
            [
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(_SCRIPT),
                "-Path",
                str(image_path),
                "-Out",
                str(out_path),
                "-Lang",
                language,
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if out_path.exists():
            return _fix_rtl_lines(out_path.read_text(encoding="utf-8", errors="replace")).strip()
        if result.returncode != 0:
            raise OcrUnavailable(
                (result.stderr or result.stdout or "OCR failed").strip()[:400]
                + "  (Install the Arabic language pack in Windows settings, or paste the text.)"
            )
        return ""
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

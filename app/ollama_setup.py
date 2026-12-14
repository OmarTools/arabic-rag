"""Download and start a local Ollama, then pull a small Arabic-capable model.

One click, no installer and no admin rights: a portable copy goes into
~/.arabic-rag/ollama and listens on 127.0.0.1:11434. If Ollama is already
installed, that copy is used instead of downloading anything.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

SERVER = os.environ.get("RAG_OLLAMA_URL", "http://127.0.0.1:11434")
ROOT = Path(os.environ.get("RAG_OLLAMA_DIR") or (Path.home() / ".arabic-rag" / "ollama"))
ARCHIVE_URL = os.environ.get(
    "RAG_OLLAMA_ARCHIVE",
    "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip",
)
try:
    from . import settings as _settings

    _SAVED_MODEL = _settings.get().get("llm_model")
except Exception:
    _SAVED_MODEL = None

DEFAULT_MODEL = os.environ.get("RAG_LLM_MODEL") or _SAVED_MODEL or "qwen2.5:1.5b"

# Tiers, lightest first. Download size and the RAM the model needs next to the
# rest of the app; the laptop here has 15.7 GB, so the 3B tier is comfortable.
MODELS = {
    "qwen2.5:1.5b": "خفيف — qwen2.5 1.5B · تنزيل 1 غ.ب · 8 غ.ب ذاكرة · أسرع",
    "qwen2.5:3b": "متوازن — qwen2.5 3B · تنزيل 1.9 غ.ب · 8 غ.ب ذاكرة · أدق",
    "qwen2.5:7b": "قوي — qwen2.5 7B · تنزيل 4.7 غ.ب · 16 غ.ب ذاكرة · للأجهزة القوية",
    "aya-expanse:8b": "عربي قوي — Aya Expanse 8B · تنزيل 5.1 غ.ب · 16 غ.ب ذاكرة",
    "command-r7b-arabic": "عربي متخصص — Command R7B Arabic · تنزيل 5.1 غ.ب · 16 غ.ب ذاكرة · استشهاد جيد",
}

# Rough download size in GB for the space check before a pull.
_MODEL_GB = {
    "1.5b": 1.2,
    "3b": 2.0,
    "7b": 5.0,
    "8b": 5.5,
}


def model_gb(model: str) -> float:
    """Guess how much disk a model tag needs."""
    name = (model or "").lower()
    for key, size in _MODEL_GB.items():
        if key in name:
            return size
    return 6.0
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,60}$")

_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_STATE: dict = {
    "stage": "idle",  # idle | prepare | download | extract | start | pull | ready | error
    "message": "",
    "percent": 0.0,
    "model": DEFAULT_MODEL,
    "error": None,
    "installed": False,
}


def _update(**changes) -> None:
    with _LOCK:
        _STATE.update(changes)


def state() -> dict:
    with _LOCK:
        snapshot = dict(_STATE)
    snapshot["running"] = _THREAD is not None and _THREAD.is_alive()
    snapshot["ollama"] = find_ollama() or ""
    snapshot["models"] = MODELS
    return snapshot


def is_running() -> bool:
    return _THREAD is not None and _THREAD.is_alive()


def validate_model(model: str) -> str:
    model = (model or "").strip() or DEFAULT_MODEL
    if not MODEL_PATTERN.match(model):
        raise ValueError("اسم النموذج غير صالح.")
    return model


# --------------------------------------------------------------------------
# Ollama binary and server
# --------------------------------------------------------------------------


def find_ollama() -> str | None:
    override = os.environ.get("RAG_OLLAMA_EXE")
    if override and Path(override).is_file():
        return override
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [ROOT / "ollama.exe", ROOT / "bin" / "ollama.exe"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Programs" / "Ollama" / "ollama.exe")
    if os.environ.get("ProgramFiles"):
        candidates.append(Path(os.environ["ProgramFiles"]) / "Ollama" / "ollama.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def server_ready(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER}/api/tags", timeout=timeout):
            return True
    except Exception:
        return False


def _flags() -> int:
    if os.name == "nt":
        return subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
    return 0


def start_server(exe: str, wait_seconds: int = 120) -> bool:
    subprocess.Popen(
        [exe, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=_flags(),
        close_fds=True,
    )
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if server_ready():
            return True
        time.sleep(1.5)
    return False


# --------------------------------------------------------------------------
# Download and unpack the portable build
# --------------------------------------------------------------------------


def free_gb() -> float:
    target = Path.home()
    try:
        return shutil.disk_usage(target).free / 1e9
    except OSError:
        return 0.0


def download_archive(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(".part")
    request = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "arabic-rag/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_report = 0.0
        with part.open("wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last_report > 0.5:
                    last_report = now
                    share = (done / total) if total else 0
                    _update(
                        percent=round(3 + share * 55, 1),
                        message=(
                            f"تنزيل Ollama… {done / 1e9:.2f} من {total / 1e9:.1f} غيغابايت"
                            if total
                            else f"تنزيل Ollama… {done / 1e9:.2f} غيغابايت"
                        ),
                    )
    part.replace(destination)
    return destination


def extract_archive(archive: Path) -> str:
    _update(stage="extract", percent=62, message="فك ضغط Ollama…")
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(ROOT)
    archive.unlink(missing_ok=True)
    exe = next(ROOT.rglob("ollama.exe"), None)
    if exe is None:
        raise RuntimeError("لم أجد ollama.exe بعد فك الضغط.")
    return str(exe)


# --------------------------------------------------------------------------
# Pull the model
# --------------------------------------------------------------------------


def _run_streaming(command: list[str], on_line) -> int:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=_flags(),
    )
    assert process.stdout is not None
    for raw in process.stdout:
        for piece in raw.replace("\r", "\n").split("\n"):
            piece = piece.strip()
            if piece:
                on_line(piece)
    return process.wait()


def pull(exe: str, model: str) -> None:
    def on_line(line: str) -> None:
        percent = re.search(r"(\d{1,3})%", line)
        if percent:
            value = min(100, int(percent.group(1)))
            _update(percent=round(66 + value * 0.33, 1), message=f"تنزيل النموذج {model}… {value}%")
        else:
            _update(message=f"{model}: {line[:140]}")

    code = _run_streaming([exe, "pull", model], on_line)
    if code != 0:
        raise RuntimeError(f"فشل تنزيل النموذج {model} (رمز {code}).")


# --------------------------------------------------------------------------
# Whole flow
# --------------------------------------------------------------------------


def run_setup(model: str = DEFAULT_MODEL) -> None:
    from .llm import get_llm

    model = validate_model(model)
    _update(stage="prepare", percent=1, message="أتحقق من Ollama…", error=None, model=model)
    try:
        exe = find_ollama()
        if not server_ready():
            needed = model_gb(model) + 1.0
            if free_gb() < needed and exe is not None:
                raise RuntimeError(
                    f"المساحة الحرة {free_gb():.1f} غيغابايت، وتحتاج نحو {needed:.0f}. فرّغ مساحة ثم أعد المحاولة."
                )
            if exe is None:
                if not sys.platform.startswith("win"):
                    raise RuntimeError("التنزيل التلقائي يدعم Windows فقط. ثبّت Ollama يدوياً.")
                if free_gb() < 8:
                    raise RuntimeError("المساحة الحرة أقل من 8 غيغابايت. فرّغ مساحة ثم أعد المحاولة.")
                _update(stage="download", percent=3, message="تنزيل Ollama…")
                archive = download_archive(ROOT / "ollama-windows-amd64.zip")
                exe = extract_archive(archive)
            _update(stage="start", percent=64, message="تشغيل Ollama…")
            if not start_server(exe):
                raise RuntimeError("لم يستجب Ollama على المنفذ 11434. أعد تشغيل التطبيق.")
        _update(stage="pull", percent=66, message=f"تنزيل النموذج {model}…")
        pull(exe, model)
        os.environ["RAG_LLM_BASE_URL"] = SERVER
        os.environ["RAG_LLM_MODEL"] = model
        get_llm().detect(force=True)
        try:
            from . import settings as _settings

            patch = {"llm_model": model}
            if model in MODELS:
                patch["llm_tier"] = model
            _settings.update(patch)
        except Exception:
            pass
        _update(stage="ready", percent=100, message="المساعد جاهز. اكتب سؤالك.", installed=True, error=None)
    except Exception as exc:
        _update(stage="error", error=str(exc), message=f"تعذر الإعداد: {exc}")


def start_setup(model: str = DEFAULT_MODEL) -> dict:
    global _THREAD
    if is_running():
        return state()
    _THREAD = threading.Thread(target=run_setup, args=(validate_model(model),), daemon=True)
    _THREAD.start()
    return state()

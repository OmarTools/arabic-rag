"""Find a usable GPU and decide where the models run.

A GPU counts as good enough when it has at least 4 GB of dedicated memory and
is a real card (NVIDIA, AMD or Intel Arc). Integrated graphics with 2 GB or
less are ignored. On such a machine:

- Ollama uses the GPU for the language model unless the user picks CPU.
- ONNX models (search, reranker) use a GPU runtime when one is installed
  (onnxruntime-gpu or onnxruntime-directml). The default package is CPU-only,
  so they stay on the CPU and nothing breaks.

Set the environment variable RAG_DEVICE=cpu or RAG_DEVICE=gpu to force a mode.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading

MIN_VRAM_GB = 4.0
_EPSILON = 0.15  # Windows often caps the reported memory of bigger cards at 4 GB

DEVICES = {
    "auto": "تلقائي — يستخدم كرت الرسومات إن وُجد",
    "gpu": "كرت الرسومات (GPU)",
    "cpu": "المعالج (CPU)",
}

_LOCK = threading.Lock()
_CACHE: dict | None = None


def _run(command: list[str], timeout: float = 8.0) -> str:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, creationflags=flags
        )
        return result.stdout if result.returncode == 0 else ""
    except Exception:
        return ""


def _vendor(name: str) -> str:
    low = (name or "").lower()
    if any(word in low for word in ("microsoft basic", "vmware", "virtualbox", "parsec", "remote", "citrix")):
        return "other"
    if "nvidia" in low or "geforce" in low or "quadro" in low or "tesla" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low or "firepro" in low:
        return "amd"
    if "intel" in low or "arc" in low:
        return "intel"
    return "other"


def _nvidia() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        candidate = r"C:\Windows\System32\nvidia-smi.exe"
        if os.path.isfile(candidate):
            exe = candidate
    if not exe:
        return []
    out = _run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus: list[dict] = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            mib = float(parts[1])
        except ValueError:
            continue
        gpus.append({"name": parts[0], "vram_gb": round(mib / 1024, 1), "vendor": "nvidia"})
    return gpus


def _windows_video() -> list[dict]:
    if os.name != "nt":
        return []
    script = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
    )
    out = _run(["powershell", "-NoProfile", "-Command", script])
    if not out.strip():
        return []
    try:
        rows = json.loads(out)
    except ValueError:
        return []
    if isinstance(rows, dict):
        rows = [rows]
    gpus: list[dict] = []
    for row in rows:
        name = str(row.get("Name") or "").strip()
        if not name:
            continue
        try:
            ram = float(row.get("AdapterRAM") or 0)
        except (TypeError, ValueError):
            ram = 0.0
        gpus.append(
            {
                "name": name,
                "vram_gb": round(ram / (1024**3), 1),
                "vendor": _vendor(name),
            }
        )
    return gpus


def _detect() -> dict:
    devices = _windows_video()
    nvidia = _nvidia()
    if nvidia:
        devices = [d for d in devices if d["vendor"] != "nvidia"] + nvidia
    good = [
        d
        for d in devices
        if d["vendor"] != "other" and d["vram_gb"] >= MIN_VRAM_GB - _EPSILON
    ]
    best = max(good, key=lambda d: d["vram_gb"]) if good else None
    return {
        "available": best is not None,
        "name": best["name"] if best else "",
        "vendor": best["vendor"] if best else "",
        "vram_gb": best["vram_gb"] if best else 0.0,
        "devices": devices,
    }


def _found(refresh: bool = False) -> dict:
    global _CACHE
    with _LOCK:
        if _CACHE is None or refresh:
            _CACHE = _detect()
        return dict(_CACHE)


def reset_cache() -> None:
    global _CACHE
    with _LOCK:
        _CACHE = None


def _choice() -> str:
    env = (os.environ.get("RAG_DEVICE") or "").strip().lower()
    if env in ("cpu", "gpu"):
        return env
    try:
        from . import settings

        value = settings.get().get("device", "auto")
        if value in DEVICES:
            return value
    except Exception:
        pass
    return "auto"


def status(refresh: bool = False) -> dict:
    found = _found(refresh)
    choice = _choice()
    effective = "gpu" if choice in ("auto", "gpu") and found["available"] else "cpu"
    if effective == "gpu":
        note = (
            f"كرت الرسومات: {found['name']} ({found['vram_gb']} غ.ب). "
            "النموذج اللغوي يعمل عليه."
        )
    elif choice == "gpu":
        note = (
            f"اخترت GPU، لكن لا يوجد كرت رسومات جيد (ذاكرة {MIN_VRAM_GB:g} غ.ب أو أكثر). "
            "سيعمل على المعالج."
        )
    elif found["devices"]:
        note = (
            f"لا يوجد كرت رسومات جيد (ذاكرة {MIN_VRAM_GB:g} غ.ب أو أكثر)، "
            "فيعمل النموذج على المعالج."
        )
    else:
        note = "لم يُعثر على كرت رسومات، فيعمل النموذج على المعالج."
    return {
        "available": found["available"],
        "name": found["name"],
        "vendor": found["vendor"],
        "vram_gb": found["vram_gb"],
        "gpus": found["devices"],
        "choice": choice,
        "effective": effective,
        "choices": DEVICES,
        "min_vram_gb": MIN_VRAM_GB,
        "note": note,
    }


def effective_device() -> str:
    return status()["effective"]


def onnx_providers(ort) -> list[str]:
    """Providers for an ONNX session: GPU first when available and allowed."""
    if effective_device() != "gpu":
        return ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    for name in ("CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider"):
        if name in available:
            return [name, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

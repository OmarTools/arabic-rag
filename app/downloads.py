"""Background downloads for the model files, with one progress state for the page.

    python -m app.downloads embedder
    python -m app.downloads reranker
    python -m app.downloads speech
"""

from __future__ import annotations

import threading

JOBS = {
    "embedder": "نموذج البحث (نحو 118 ميغابايت)",
    "reranker": "نموذج الترتيب (نحو 279 ميغابايت)",
    "speech": "نموذج الصوت (نحو 480 ميغابايت)",
}

_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_STATE: dict = {"job": None, "stage": "idle", "message": "", "percent": 0.0, "error": None}


def _update(**changes) -> None:
    with _LOCK:
        _STATE.update(changes)


def state() -> dict:
    with _LOCK:
        snapshot = dict(_STATE)
    snapshot["running"] = _THREAD is not None and _THREAD.is_alive()
    snapshot["jobs"] = JOBS
    return snapshot


def is_running() -> bool:
    return _THREAD is not None and _THREAD.is_alive()


def _progress(percent: float, message: str) -> None:
    _update(percent=round(max(0.0, min(float(percent), 100.0)), 1), message=message)


# --------------------------------------------------------------------------
# each job
# --------------------------------------------------------------------------


def _embedder() -> None:
    from . import embedder

    _progress(2, "تنزيل نموذج البحث…")
    embedder.download(report=_progress)
    embedder.get_embedder().error = None
    embedder.warm()


def _reranker() -> None:
    from . import rerank

    rerank.download(report=_progress)


def _speech() -> None:
    from faster_whisper import WhisperModel

    from . import stt

    size = stt.model_name()
    _progress(5, f"تنزيل نموذج الصوت ({size})…")
    WhisperModel(size, device="cpu", compute_type="int8")
    _progress(100, "نموذج الصوت جاهز.")


_RUNNERS = {"embedder": _embedder, "reranker": _reranker, "speech": _speech}


def run(job: str) -> None:
    _update(job=job, stage="download", message="أبدأ التنزيل…", percent=0.0, error=None)
    try:
        _RUNNERS[job]()
        _update(stage="ready", percent=100, message="تم التنزيل. الملف جاهز.", error=None)
    except Exception as exc:
        _update(stage="error", error=str(exc), message=f"تعذر التنزيل: {exc}")


def start(job: str) -> dict:
    global _THREAD
    if job not in _RUNNERS:
        raise ValueError("ملف غير معروف.")
    if is_running():
        return state()
    _THREAD = threading.Thread(target=run, args=(job,), daemon=True)
    _THREAD.start()
    return state()


def main() -> int:
    import argparse
    import sys
    import time

    parser = argparse.ArgumentParser(description="Download a model file.")
    parser.add_argument("job", choices=sorted(_RUNNERS))
    args = parser.parse_args()

    start(args.job)
    last = ""
    while is_running():
        current = state()
        line = f"[{current['percent']:5.1f}%] {current['message']}"
        if line != last:
            print(line, flush=True)
            last = line
        time.sleep(0.5)
    final = state()
    if final["stage"] == "ready":
        print("Ready.")
        return 0
    print(f"Failed: {final['error'] or final['message']}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

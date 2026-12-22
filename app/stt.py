"""Speech to text for Arabic audio, with faster-whisper.

The model is downloaded on first use (about 480 MB for "small"). Set
RAG_WHISPER_MODEL to "base" (about 145 MB, lower quality) or "medium" (better,
about 1.5 GB) if you want something else.
"""

from __future__ import annotations

import os
import threading

_MODEL = None
_LOCK = threading.Lock()


def model_name() -> str:
    return os.environ.get("RAG_WHISPER_MODEL", "small")


def _load():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            from faster_whisper import WhisperModel

            _MODEL = WhisperModel(
                model_name(),
                device="cpu",
                compute_type="int8",
                cpu_threads=max(1, (os.cpu_count() or 4) // 2),
            )
    return _MODEL


def _stamp(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def _decode_audio(path: str):
    """Decode any audio file to 16 kHz mono float32 with PyAV.

    faster-whisper's own decoder calls av.open(metadata_errors=...), which some
    PyAV versions reject. This fallback uses the basic open() call instead.
    """
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(path, mode="r") as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for piece in resampler.resample(frame):
                chunks.append(piece.to_ndarray())
        for piece in resampler.resample(None):
            chunks.append(piece.to_ndarray())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm = np.concatenate([chunk.reshape(-1) for chunk in chunks]).astype(np.float32)
    return pcm / 32768.0


def transcribe(data: bytes, filename: str):
    """Return Sections of roughly 45 seconds, with a timestamp reference."""
    import tempfile
    from pathlib import Path

    from .extract import Section

    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ".wav"
    handle, path = tempfile.mkstemp(suffix=suffix, prefix="rag-audio-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        model = _load()
        try:
            segments, _info = model.transcribe(str(path), language="ar", vad_filter=True, beam_size=1)
        except TypeError:
            audio = _decode_audio(str(path))
            segments, _info = model.transcribe(audio, language="ar", vad_filter=True, beam_size=1)
        sections: list[Section] = []
        buffer: list[str] = []
        start = 0.0
        for segment in segments:
            if not buffer:
                start = segment.start
            buffer.append(segment.text.strip())
            if segment.end - start >= 45:
                sections.append(Section(" ".join(buffer), f"audio {_stamp(start)}"))
                buffer = []
        if buffer:
            sections.append(Section(" ".join(buffer), f"audio {_stamp(start)}"))
        return sections
    finally:
        Path(path).unlink(missing_ok=True)

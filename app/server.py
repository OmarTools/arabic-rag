"""FastAPI server for the local Arabic RAG assistant."""

from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from . import downloads, embedder, hardware, ocr, ollama_setup, rag, rerank, settings, store
from .ingest import ingest_bytes, ingest_text
from .llm import get_llm

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=embedder.warm, daemon=True).start()
    threading.Thread(target=get_llm().detect, daemon=True).start()
    yield


app = FastAPI(title="Arabic RAG", version="0.1.0", lifespan=lifespan)


class AskBody(BaseModel):
    question: str
    k: int | None = None
    history: list[dict] | None = None
    expand: bool | None = None
    doc_ids: list[int] | None = None
    rerank: str | None = None


class TextBody(BaseModel):
    title: str = "ملاحظة"
    text: str


class SetupBody(BaseModel):
    model: str = ollama_setup.DEFAULT_MODEL


class SettingsBody(BaseModel):
    reranker: str | None = None
    top_k: int | None = None
    expand: bool | None = None
    llm_tier: str | None = None
    llm_model: str | None = None
    num_ctx: int | None = None
    num_thread: int | None = None
    device: str | None = None


class DownloadBody(BaseModel):
    job: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/logo.png")
async def logo() -> FileResponse:
    return FileResponse(WEB_DIR / "logo.png")


@app.get("/favicon.png")
async def favicon() -> FileResponse:
    return FileResponse(WEB_DIR / "favicon.png")


@app.get("/api/status")
async def status() -> dict:
    ocr_ok, ocr_note = ocr.available()
    return {
        "embedder": embedder.status(),
        "llm": get_llm().info(),
        "store": store.stats(),
        "ocr": {"ready": ocr_ok, "note": ocr_note},
        "setup": ollama_setup.state(),
        "reranker": rerank.status(),
        "downloads": downloads.state(),
        "settings": settings.get(),
        "hardware": hardware.status(),
    }


@app.get("/api/settings")
async def get_settings() -> dict:
    return {
        "settings": settings.get(),
        "defaults": settings.DEFAULTS,
        "rerank_modes": rerank.MODES,
        "tiers": ollama_setup.MODELS,
        "reranker_ready": rerank.available(),
        "embedder_downloaded": embedder.ONNX_PATH.exists(),
        "llm": get_llm().info(),
        "devices": hardware.DEVICES,
        "hardware": hardware.status(),
    }


@app.post("/api/settings")
async def save_settings(body: SettingsBody) -> dict:
    patch = body.model_dump(exclude_none=True)
    previous = settings.get().get("device")
    saved = settings.update(patch)
    if "llm_model" in patch:
        get_llm().detect(force=True)
    if saved.get("device") != previous:
        # Reload the ONNX models so they pick the new device; the search model
        # warms again in the background. Speech-to-text stays on the CPU.
        embedder.reset()
        rerank.reset()
        threading.Thread(target=embedder.warm, daemon=True).start()
    return {"settings": saved, "reranker": rerank.status(), "hardware": hardware.status()}


@app.post("/api/setup/models")
async def start_download(body: DownloadBody) -> dict:
    try:
        return downloads.start(body.job)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/setup/models")
async def download_status() -> dict:
    return downloads.state()


@app.get("/api/documents")
async def documents() -> dict:
    return {"documents": store.list_documents()}


@app.post("/api/upload")
async def upload(request: Request, name: str = "file") -> dict:
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")
    try:
        summary = await run_in_threadpool(ingest_bytes, data, name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return summary


@app.post("/api/text")
async def add_text(body: TextBody) -> dict:
    try:
        return await run_in_threadpool(ingest_text, body.text, body.title or "ملاحظة")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/setup/ollama")
async def setup_ollama(body: SetupBody | None = None) -> dict:
    model = (body.model if body else ollama_setup.DEFAULT_MODEL)
    try:
        return ollama_setup.start_setup(model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/setup/ollama")
async def setup_ollama_status() -> dict:
    return ollama_setup.state()


@app.post("/api/ask")
async def ask(body: AskBody) -> dict:
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="اكتب سؤالاً أولاً.")
    k = max(1, min(body.k, 12)) if body.k else None
    try:
        return await run_in_threadpool(
            rag.ask, body.question, k, body.history or [], body.expand, body.doc_ids, body.rerank
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/ask/stream")
async def ask_stream(body: AskBody) -> StreamingResponse:
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="اكتب سؤالاً أولاً.")
    k = max(1, min(body.k, 12)) if body.k else None

    async def events():
        generator = rag.ask_stream(
            body.question, k, body.history or [], body.expand, body.doc_ids, body.rerank
        )
        async for event in iterate_in_threadpool(generator):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/search")
async def search(q: str, k: int = 8, doc_ids: str = "") -> dict:
    ids = [int(part) for part in doc_ids.split(",") if part.strip().isdigit()]
    return {"results": store.search(q, k=k, doc_ids=ids or None)}


@app.delete("/api/documents/{doc_id}")
async def delete(doc_id: int) -> dict:
    return {"deleted": store.delete_document(doc_id)}


def main() -> None:
    import uvicorn

    print("Arabic RAG is starting on http://127.0.0.1:8077")
    uvicorn.run(app, host="127.0.0.1", port=8077, log_level="info")


if __name__ == "__main__":
    main()

# مساعدي — Arabic RAG on your own laptop

<p align="center">
  <img src="web/logo.png" width="96" alt="مساعدي logo" />
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi&logoColor=white"></a>
  <a href="https://onnxruntime.ai/"><img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX_Runtime-CPU-005CED"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-146b52"></a>
</p>

<p align="center"><a href="README.ar.md">العربية</a> · <b>English</b></p>

> A personal assistant that reads **your** files (PDF, Word, Excel, text, images, audio)
> and answers in Arabic or English, with sources. It runs on a normal CPU laptop:
> one 118 MB embedding model, SQLite, and an optional 1–8B local language model.
> No cloud key, no server, no GPU.

<p align="center">
  <img src="web/screenshot.png" alt="مساعدي screenshot" width="80%" />
</p>

---

## ✨ Highlights

- **Arabic-first.** Normalization (alef, ya, ta marbuta, diacritics, tatweel, digits),
  clitic stripping, and an Arabic-aware tokenizer, applied the same way at index and query time.
- **Hybrid search.** BM25 + dense cosine, fused with reciprocal rank fusion, plus an
  optional cross-encoder reranker.
- **Answers with citations.** `[n]` passage numbers, streaming word by word, refusal when the
  answer is not in your documents.
- **Optional local LLM.** Auto-detects Ollama / LM Studio / llama.cpp, or falls back to
  showing the best passages.
- **One-click setup.** Downloads a portable Ollama and pulls a model from the page.
- **Scanned PDFs.** Page-by-page OCR through the Windows engine, no extra download.
- **Audio.** Arabic speech-to-text with faster-whisper.
- **MCP server.** Expose the same library to any MCP client.

## 🚀 Quick start

### Option A — one file (Windows, no Python needed)

Download `arabic-rag.exe` from the [latest release](https://github.com/OmarTools/arabic-rag/releases/latest),
double-click it, and wait. On the first run it downloads the search model (about 120 MB),
then opens the page in your browser at `http://127.0.0.1:8077`.

Your documents and settings live in `~/.arabic-rag`, so they stay between runs.
The speech model (about 480 MB for "small") downloads the first time you add an audio file.

### Option B — from source (Python 3.10+)

```bash
pip install -r requirements.txt
python -m app.setup_models      # downloads the embedding model, ~118 MB, once
python -m app.server            # http://127.0.0.1:8077
```

On Windows you can also double-click `start.cmd`.

Then drag files into the page and ask a question.

To get written answers instead of "closest passages", open the app and press
**«تنزيل وإعداد تلقائي»** in the sidebar, or run:

```bash
python -m app.setup_ollama            # ~3 GB total, once
```

That downloads a portable copy of Ollama into `~/.arabic-rag/ollama`, starts it on
port 11434, and pulls `qwen2.5:1.5b`. No installer, no admin rights, no PATH change.
If Ollama is already installed, the app uses that copy and only pulls the model.

Without a model the app still searches and shows the best passages, so it is never broken.

## 🧠 How it answers

1. The question is normalized the same way as the documents.
2. BM25 (Arabic tokens) returns the top 18, dense search returns the top 18.
3. Reciprocal rank fusion merges both lists into a pool of about 18 passages.
4. The reranker orders that pool: a word-coverage score by default, or a cross-encoder
   if you download it. The best 6 go to the model.
5. If the model is running, it rewrites the question into three search wordings (formal
   Arabic, synonyms, and names or numbers), searches with each, and fuses the results.
   This helps a lot with dialect wording. Turn it off with the «بحث ذكي» toggle.
6. The local model answers from those passages only, in the language of the question,
   with `[n]` citation numbers, and streams the words into the page as it writes.
   If the passages do not contain the answer it says so.

Query time on this kind of laptop: about 10–40 ms for a small library, plus the model's
writing time (a 1.5B model on a CPU writes about 10–20 words per second).

## ⚙️ Settings in the page

Press the ⚙ button in the top bar. Everything there is saved to
`~/.arabic-rag/settings.json` and used by the next question.

| Setting | Meaning |
| --- | --- |
| Reranking | `off`, `fast` (no download, milliseconds) or `model` |
| Passages | how many passages the model reads: 4, 6 or 8 |
| Context | the model's context window: 2048 to 16384 tokens |
| Model | the language model tier, see below |
| Threads | CPU threads for the model; 0 lets the runtime decide |
| Device | `auto` (uses a good GPU when found), `gpu`, or `cpu` |
| Downloads | embedder, cross-encoder and speech model, with a progress bar |

The app looks for a real graphics card with at least 4 GB of memory (NVIDIA or
AMD; integrated graphics with 2 GB are ignored). When it finds one, Ollama puts
the language model on the GPU automatically. Choose `cpu` to keep it on the
processor. The search and reranker models use a GPU only if you install
`onnxruntime-gpu` or `onnxruntime-directml` in the source install; speech-to-text
stays on the CPU. The page shows the active device in the top bar.

The cross-encoder is `Xenova/bge-reranker-base` in int8 ONNX, about 279 MB and
multilingual, so Arabic works. It loads only when you choose `model`; without the
files the search falls back to `fast` and never breaks. It costs about 30–60 ms for
eight short passages on this class of CPU.

### Model tiers

The same dialog can download any of these and use it right away:

| Tier | Download | RAM | Note |
| --- | --- | --- | --- |
| `qwen2.5:1.5b` | 1 GB | 8 GB | fastest, good enough for short answers |
| `qwen2.5:3b` | 1.9 GB | 8 GB | better Arabic, comfortable here |
| `qwen2.5:7b` | 4.7 GB | 16 GB | strongest general model |
| `aya-expanse:8b` | 5.1 GB | 16 GB | strong Arabic writing |
| `command-r7b-arabic` | 5.1 GB | 16 GB | Arabic-tuned, good with citations |

The app checks free disk space before it starts a pull. A bigger model writes more
slowly on a CPU: about 10–20 words per second for 1.5B, 4–8 for 7B.

## 📁 What each file does

| File | Job |
| --- | --- |
| `app/normalize.py` | Arabic normalization and a light tokenizer with clitic stripping |
| `app/extract.py` | PDF, DOCX, XLSX, CSV, TXT, HTML, image, audio to text, with page/sheet/time references; scans are OCR'd page by page |
| `app/ocr.py` + `tools/win_ocr.ps1` | Arabic OCR through the Windows engine, no extra download |
| `app/stt.py` | Arabic speech to text with faster-whisper (downloads on first use) |
| `app/chunker.py` | sentence-aware chunks, about 220 words, 45-word overlap, heading kept |
| `app/embedder.py` | multilingual-e5-small ONNX int8, 384-d, E5 prefixes, CPU |
| `app/store.py` | SQLite + in-memory cosine + BM25, fused with reciprocal rank fusion |
| `app/rerank.py` | reorders the passages: a fast lexical score by default, or an optional cross-encoder |
| `app/settings.py` | the user settings in `~/.arabic-rag/settings.json` |
| `app/downloads.py` | background download of the model files, with progress for the page |
| `app/llm.py` | Ollama or OpenAI-compatible client, auto-detected |
| `app/rag.py` | Arabic prompt, citations, refusal when the answer is not in the documents |
| `app/ollama_setup.py` | one-click download and start of Ollama, then pull the model |
| `app/server.py` | FastAPI and the API |
| `web/index.html` | Arabic RTL interface |
| `mcp_server.py` | the same library as an MCP server for other assistants |

## 🔧 Settings (environment variables)

| Variable | Meaning |
| --- | --- |
| `RAG_LLM_BASE_URL` | force a model server, e.g. `http://127.0.0.1:11434` (Ollama) or `http://127.0.0.1:1234/v1` |
| `RAG_LLM_MODEL` | force a model name |
| `RAG_LLM_API_KEY` | key, only if your local server asks for one |
| `RAG_WHISPER_MODEL` | `base`, `small` (default), `medium` |
| `RAG_OLLAMA_DIR` | where the portable Ollama copy goes (default `~/.arabic-rag/ollama`) |
| `RAG_OLLAMA_EXE` | use a specific `ollama.exe` |
| `RAG_PDF_OCR` | `0` disables OCR for scanned PDF pages |
| `RAG_EMBED_REPO` | another ONNX embedding model |
| `RAG_DATA_DIR` | where `rag.db` lives (default `data/`) |
| `RAG_MODEL_DIR` | where models live (default `~/.arabic-rag/models`) |
| `RAG_SETTINGS_FILE` | another settings file (default `~/.arabic-rag/settings.json`) |
| `RAG_RERANK_REPO` | another cross-encoder repository |

## 🔌 MCP

Give another assistant access to the same library:

```json
{
  "mcpServers": {
    "arabic-rag": {
      "command": "python",
      "args": ["C:/full/path/arabic-rag/mcp_server.py"]
    }
  }
}
```

Tools: `search_documents`, `ask_documents`, `list_documents`, `add_file`.

## 📊 Check the quality on your own files

Ask 30–50 real questions and look at the top passage in the panel.
If the right passage is missing, fix chunking or normalization first, not the model.
If the right passage is there and the answer is wrong, tighten the prompt or shorten the context.

For a number instead of a look, write your questions in `tools/eval_questions.json`
(`{"question": "...", "doc": "part of the file name"}`) and run:

```bash
python -X utf8 -m tools.eval_retrieval --k 5
```

It prints hit@5 and MRR: how often the right document is in the top 5 passages,
and how near the first correct passage is. Add `--expand` to test query rewriting,
and `--reranker fast` or `--reranker model` to compare the rerankers.

## 🎨 Logo

The logo is drawn by `python -m tools.make_logo` (needs Pillow): it writes
`web/logo.png` and `web/favicon.png`.

## ⚠️ Limits

- Images need the Arabic OCR language pack in Windows settings. Without it, paste the text.
- Audio needs `faster-whisper` and a one-time model download (`python -m app.setup_models --whisper`).
- Legacy `.doc` files are not supported. Save as `.docx`.
- A scanned PDF page is OCR'd only when it has no text layer and at least one image.
  Set `RAG_PDF_OCR=0` to turn that off and index faster.
- The same file uploaded twice is not indexed twice.
- The default reranker is lexical, not a neural one. The cross-encoder is optional
  because it is 279 MB and adds latency; measure it with the eval script first.

## 📄 License

MIT — see [LICENSE](LICENSE).

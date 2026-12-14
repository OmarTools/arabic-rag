"""MCP server (stdio) so any MCP client can query the same document library.

Run:  python mcp_server.py
Add to an MCP client config, for example:
  { "mcpServers": { "arabic-rag": { "command": "python", "args": ["C:/path/to/mcp_server.py"] } } }
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import store  # noqa: E402
from app.ingest import ingest_bytes, ingest_path  # noqa: E402
from app.rag import ask  # noqa: E402

PROTOCOL = "2024-11-05"
SERVER_INFO = {"name": "arabic-rag", "version": "0.1.0"}

TOOLS = [
    {
        "name": "search_documents",
        "description": "Search the user's personal documents (Arabic and English) and return the best passages with sources.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search words, Arabic or English."},
                "k": {"type": "integer", "description": "How many passages to return (default 6)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ask_documents",
        "description": "Answer a question using only the user's documents, with citation numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "k": {"type": "integer", "description": "How many passages to read (default 6)."},
            },
            "required": ["question"],
        },
    },
    {
        "name": "list_documents",
        "description": "List the documents that are indexed.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_file",
        "description": "Index a file from disk (PDF, DOCX, XLSX, TXT, CSV, HTML, image or audio).",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Full path to the file."}},
            "required": ["path"],
        },
    },
]


def _text(value: str) -> dict:
    return {"content": [{"type": "text", "text": value}]}


def call_tool(name: str, arguments: dict) -> dict:
    if name == "search_documents":
        hits = store.search(arguments.get("query", ""), k=int(arguments.get("k", 6) or 6))
        if not hits:
            return _text("لا نتائج.")
        blocks = []
        for number, hit in enumerate(hits, 1):
            location = hit["doc"] + (f" — {hit['ref']}" if hit.get("ref") else "")
            blocks.append(f"[{number}] {location}\n{hit['text']}")
        return _text("\n\n".join(blocks))

    if name == "ask_documents":
        result = ask(arguments.get("question", ""), k=int(arguments.get("k", 6) or 6))
        sources = "\n".join(
            f"[{i}] {s['doc']} — {s.get('ref', '')}" for i, s in enumerate(result["sources"], 1)
        )
        return _text(result["answer"] + (f"\n\nالمصادر:\n{sources}" if sources else ""))

    if name == "list_documents":
        docs = store.list_documents()
        if not docs:
            return _text("المكتبة فارغة.")
        return _text("\n".join(f"- {d['name']} ({d['chunks']} مقطع)" for d in docs))

    if name == "add_file":
        path = Path(arguments["path"]).expanduser()
        if not path.exists():
            return _text(f"لم أجد الملف: {path}")
        summary = ingest_path(path)
        return _text(f"أضفت {summary['name']} ({summary['chunks']} مقطع).")

    raise ValueError(f"Unknown tool: {name}")


def handle(request: dict) -> dict | None:
    method = request.get("method")
    request_id = request.get("id")
    params = request.get("params") or {}

    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO}
    elif method == "notifications/initialized":
        return None
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            result = call_tool(params.get("name", ""), params.get("arguments") or {})
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}
    elif method == "ping":
        result = {}
    else:
        if request_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if request_id is None:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle(request)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

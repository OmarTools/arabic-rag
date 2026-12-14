"""Quick end-to-end check against the running server (dev only)."""

import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8077"


def call(path, data=None, method=None):
    body = json.dumps(data).encode() if data is not None and not isinstance(data, bytes) else data
    request = urllib.request.Request(f"{BASE}{path}", data=body, method=method or ("POST" if body is not None else "GET"))
    if data is not None and not isinstance(data, bytes):
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode())


for _ in range(60):
    try:
        status = call("/api/status")
        break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("server did not start")

emb = status["embedder"]
print("embedder:", emb["ready"], emb["dim"], emb["error"])
print("llm:", status["llm"]["ready"], status["llm"]["model"], status["llm"]["error"])
print("ocr:", status["ocr"])

samples = Path("samples")
for path in sorted(samples.iterdir()):
    started = time.time()
    summary = call(f"/api/upload?name={urllib.parse.quote(path.name)}", path.read_bytes(), method="POST")
    print(f"upload {path.name}: {summary['chunks']} chunks, embedded={summary['embedded']}, {time.time()-started:.1f}s, notice={summary['notice']}")

questions = [
    "ما قيمة الإيجار الشهري ومبلغ التأمين؟",
    "كم تبلغ ميزانية التسويق المعتمدة؟",
    "أي فاتورة متأخرة ومن أي عميل؟",
    "كم يوم إجازة سنوية للموظف الجديد؟",
    "وش الشروط عشان ما اجدد العقد؟",
    "ما رقم السجل التجاري للطرف الأول؟",
    "من المسؤول عن متابعة عقد المورد؟",
]

for question in questions:
    started = time.time()
    result = call("/api/ask", {"question": question, "k": 6})
    top = result["sources"][0] if result["sources"] else {}
    print(f"\nQ: {question}  ({time.time()-started:.2f}s, mode={result['mode']})")
    print("  top:", top.get("doc"), top.get("ref"), "| score", top.get("score"), "| bm25", top.get("bm25"), "| dense", top.get("dense"))
    print("  answer:", result["answer"][:200].replace("\n", " "))

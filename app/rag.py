"""Question answering over the user's documents."""

from __future__ import annotations

import re

from . import rerank, settings
from .llm import get_llm
from .normalize import detect_language
from .store import search

SYSTEM_AR = """أنت مساعد عربي شخصي يقرأ مستندات صاحبه فقط.
قواعد صارمة:
1. أجب من المقاطع المرفقة فقط. لا تستخدم معرفة من خارجها.
2. إذا لم يوجد الجواب في المقاطع فاكتب: «لا أجد هذه المعلومة في مستنداتك.»
3. اكتب الجواب بنفس لغة سؤال المستخدم، بالعربية الفصحى الواضحة إذا كان السؤال عربياً.
4. بعد كل معلومة اذكر رقم المقطع بين قوسين، مثل [2].
5. كن مختصراً: فقرة أو نقاط قصيرة، بلا مقدمات ولا تكرار للسؤال.
6. انقل الأرقام والأسماء والمصطلحات كما هي في المقاطع."""

SYSTEM_EN = """You are a personal assistant that answers only from the user's documents.
Rules:
1. Use only the passages below. Do not use outside knowledge.
2. If the answer is not in the passages, say: "I cannot find this in your documents."
3. Answer in the language of the question.
4. Cite the passage number in brackets after each fact, like [2].
5. Be short: one paragraph or a few bullets, no preamble."""

NO_ANSWER = "لا أجد هذه المعلومة في مستنداتك."

REWRITE_PROMPT = """اكتب ثلاث صيغ بحث قصيرة عن السؤال التالي.
- صيغة أولى بالفصحى.
- صيغة ثانية بمرادفات ومصطلحات رسمية بديلة.
- صيغة ثالثة بأسماء الأعلام أو الأرقام المذكورة، مع كلمات مفتاحية فقط.
اكتب كل صيغة في سطر مستقل، بلا ترقيم ولا شرح، ولا تزيد الصيغة على 12 كلمة.

السؤال: {question}"""


def _context(hits: list[dict]) -> str:
    blocks = []
    for number, hit in enumerate(hits, 1):
        location = f"{hit['doc']}"
        if hit.get("ref"):
            location += f" — {hit['ref']}"
        blocks.append(f"[{number}] ({location})\n{hit['text'].strip()}")
    return "\n\n".join(blocks)


def _history_messages(history: list[dict] | None, limit: int = 6) -> list[dict]:
    messages = []
    for turn in (history or [])[-limit:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:2000]})
    return messages


def _messages(question: str, hits: list[dict], history: list[dict] | None, language: str) -> list[dict]:
    system = SYSTEM_AR if language == "ar" else SYSTEM_EN
    if language == "ar":
        user = f"المقاطع:\n\n{_context(hits)}\n\nالسؤال: {question}"
    else:
        user = f"Passages:\n\n{_context(hits)}\n\nQuestion: {question}"
    messages = [{"role": "system", "content": system}]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": user})
    return messages


def _citations(answer: str, hits: list[dict]) -> list[dict]:
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)})
    keep = [hit for number, hit in enumerate(hits, 1) if number in cited]
    return keep or hits[:3]


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------


def rewrite_queries(question: str, llm) -> list[str]:
    """Ask the small model for search wordings closer to the documents."""
    text = llm.chat(
        [{"role": "user", "content": REWRITE_PROMPT.format(question=question)}],
        temperature=0.2,
        max_tokens=120,
    )
    variants: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^[\s\-\*\u2022\d.)\]]+", "", line).strip().strip("\"«»'")
        if 3 <= len(line) <= 200 and line not in variants:
            variants.append(line)
    return variants[:3]


def retrieve(
    question: str,
    k: int | None = None,
    expand: bool | None = None,
    doc_ids: list[int] | None = None,
    rerank_mode: str | None = None,
) -> list[dict]:
    """Hybrid search, then rerank. Settings supply k, expand and the reranker mode
    when the caller passes None."""
    config = settings.get()
    k = int(k or config["top_k"])
    expand = config["expand"] if expand is None else expand

    # A wide pool gives the reranker something to choose from.
    base_pool = max(k * 3, 12) if expand else max(k * 2, 8)
    base = search(question, k=base_pool, doc_ids=doc_ids)

    if not expand:
        return rerank.rerank(question, base, rerank_mode)[:k]

    llm = get_llm()
    llm.detect()
    if not llm.ready:
        return rerank.rerank(question, base, rerank_mode)[:k]

    try:
        variants = rewrite_queries(question, llm)
    except Exception:
        variants = []
    if not variants:
        return rerank.rerank(question, base, rerank_mode)[:k]

    lists = [base] + [search(variant, k=max(k * 2, 8), doc_ids=doc_ids) for variant in variants]
    scores: dict[int, float] = {}
    by_id: dict[int, dict] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, 1):
            chunk_id = hit["id"]
            by_id[chunk_id] = hit
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)

    pool = sorted(scores.items(), key=lambda item: -item[1])[: max(k * 2, 10)]
    fused: list[dict] = []
    for chunk_id, score in pool:
        item = dict(by_id[chunk_id])
        item["score"] = round(float(score), 6)
        fused.append(item)
    return rerank.rerank(question, fused, rerank_mode)[:k]


# --------------------------------------------------------------------------
# answers
# --------------------------------------------------------------------------


def _extractive_intro() -> str:
    return (
        "لا يوجد نموذج لغوي محلي جاهز الآن، لذلك لا أستطيع كتابة جواب. "
        "هذه أقرب المقاطع من مستنداتك، وستجدها مفتوحة بالأسفل."
    )


def _extractive(question: str, hits: list[dict], notice: str | None) -> dict:
    if not hits:
        return {"answer": NO_ANSWER, "sources": [], "mode": "extractive", "model": None, "notice": notice}
    return {
        "answer": _extractive_intro(),
        "sources": hits[:4],
        "mode": "extractive",
        "model": None,
        "notice": notice,
    }


def ask(
    question: str,
    k: int | None = None,
    history: list[dict] | None = None,
    expand: bool | None = None,
    doc_ids: list[int] | None = None,
    rerank_mode: str | None = None,
) -> dict:
    question = (question or "").strip()
    if not question:
        raise ValueError("Empty question.")

    hits = retrieve(question, k=k, expand=expand, doc_ids=doc_ids, rerank_mode=rerank_mode)
    llm = get_llm()
    llm.detect()
    language = detect_language(question)

    if not llm.ready:
        return _extractive(question, hits, llm.error)

    if not hits:
        return {"answer": NO_ANSWER, "sources": [], "mode": "llm", "model": llm.model, "notice": None}

    try:
        answer = llm.chat(_messages(question, hits, history, language))
    except Exception as exc:
        return _extractive(question, hits, f"Local model error: {exc}")

    if not answer:
        return _extractive(question, hits, "The local model returned an empty answer.")

    return {
        "answer": answer,
        "sources": _citations(answer, hits),
        "mode": "llm",
        "model": llm.model,
        "notice": None,
    }


def ask_stream(
    question: str,
    k: int | None = None,
    history: list[dict] | None = None,
    expand: bool | None = None,
    doc_ids: list[int] | None = None,
    rerank_mode: str | None = None,
):
    """Yield events while the answer is written: sources, tokens, then done."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Empty question.")

    hits = retrieve(question, k=k, expand=expand, doc_ids=doc_ids, rerank_mode=rerank_mode)
    llm = get_llm()
    llm.detect()
    language = detect_language(question)

    if not llm.ready:
        yield {"type": "sources", "sources": hits[:4], "mode": "extractive"}
        yield {"type": "token", "text": _extractive_intro()}
        yield {"type": "done", "mode": "extractive", "model": None, "notice": llm.error}
        return

    if not hits:
        yield {"type": "sources", "sources": [], "mode": "llm"}
        yield {"type": "token", "text": NO_ANSWER}
        yield {"type": "done", "mode": "llm", "model": llm.model, "notice": None}
        return

    yield {"type": "sources", "sources": hits, "mode": "llm"}
    pieces: list[str] = []
    try:
        for piece in llm.chat_stream(_messages(question, hits, history, language)):
            pieces.append(piece)
            yield {"type": "token", "text": piece}
    except Exception as exc:
        yield {"type": "done", "mode": "llm", "model": llm.model, "notice": f"تعذر النموذج: {exc}"}
        return

    answer = "".join(pieces)
    yield {"type": "sources_final", "sources": _citations(answer, hits)}
    yield {"type": "done", "mode": "llm", "model": llm.model, "notice": None}

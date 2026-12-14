"""Measure retrieval quality: hit@k and MRR on a small set of real questions.

Run from the project root after you add your documents:
    python -X utf8 -m tools.eval_retrieval
    python -X utf8 -m tools.eval_retrieval --k 5 --expand --questions tools/eval_questions.json

Each question names the document that holds the answer. A hit means that
document appears in the top k passages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import rag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="tools/eval_questions.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--expand", action="store_true", help="use query rewriting (needs a model)")
    parser.add_argument(
        "--reranker",
        default=None,
        choices=["off", "fast", "model"],
        help="reranker mode (default: from settings)",
    )
    args = parser.parse_args()

    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("No questions found.")

    hits = 0
    reciprocal = 0.0
    missing: list[str] = []

    for case in cases:
        question = case["question"]
        expected = case["doc"]
        found = rag.retrieve(question, k=args.k, expand=args.expand, rerank_mode=args.reranker)
        rank = next(
            (number for number, hit in enumerate(found, 1) if expected in hit["doc"]),
            0,
        )
        if rank:
            hits += 1
            reciprocal += 1.0 / rank
        else:
            top = found[0]["doc"] if found else "—"
            missing.append(f"{question}  (expected {expected}, got {top})")
        mark = f"@{rank}" if rank else "MISS"
        print(f"{mark:>5}  {question}")

    total = len(cases)
    print()
    print(f"hit@{args.k}: {hits}/{total} = {hits / total:.0%}")
    print(f"MRR:       {reciprocal / total:.3f}")
    if missing:
        print("\nmisses:")
        for line in missing:
            print(" -", line)


if __name__ == "__main__":
    main()

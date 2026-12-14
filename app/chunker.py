"""Sentence-aware chunking for Arabic text.

Arabic sentences are short and lose meaning when cut by character count, so
chunks are built from whole sentences, and the heading that precedes a chunk is
kept as a prefix of that chunk.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?\u061f\u06d4\u2026])\s+")


def _split_line(line: str, target_words: int) -> list[str]:
    pieces: list[str] = []
    for part in _SENTENCE_END.split(line):
        part = part.strip()
        if not part:
            continue
        words = part.split()
        if len(words) <= target_words:
            pieces.append(" ".join(words))
        else:  # very long unpunctuated line, common in scanned tables
            for start in range(0, len(words), target_words):
                pieces.append(" ".join(words[start : start + target_words]))
    return pieces


def split_sentences(text: str, target_words: int = 220) -> list[str]:
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            sentences.extend(_split_line(line, target_words))
    return sentences


def chunk_section(
    text: str,
    ref: str = "",
    title: str = "",
    target_words: int = 220,
    max_words: int = 330,
    overlap_words: int = 45,
) -> list[dict]:
    """Return chunks of about target_words, with a sentence overlap.

    Every chunk carries the document title and the heading above it, so a
    retrieved clause still arrives with the document it belongs to.
    """

    # Each sentence remembers the heading that came before it.
    tagged: list[tuple[str, str]] = []
    heading = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
            continue
        for sentence in _split_line(line, target_words):
            tagged.append((heading, sentence))

    chunks: list[dict] = []
    current: list[tuple[str, str]] = []
    current_words = 0

    def body_of(items: list[tuple[str, str]]) -> str:
        return " ".join(sentence for _head, sentence in items)

    def push(items: list[tuple[str, str]]) -> None:
        if not items:
            return
        heading = items[0][0]
        label = f"{title} \u203a {heading}" if heading else title
        body = body_of(items)
        chunks.append(
            {
                "heading": label,
                "text": f"{label}\n{body}" if label else body,
                "ref": ref,
            }
        )

    def flush() -> None:
        nonlocal current, current_words
        push(current)
        tail: list[tuple[str, str]] = []
        tail_words = 0
        for item in reversed(current):
            tail.insert(0, item)
            tail_words += len(item[1].split())
            if tail_words >= overlap_words:
                break
        if tail_words > max_words // 2:
            tail = current[-1:]
            tail_words = len(current[-1][1].split())
        current = tail
        current_words = tail_words

    for item in tagged:
        words = len(item[1].split())
        if current and current_words + words > max_words:
            flush()
        current.append(item)
        current_words += words
        if current_words >= target_words:
            flush()

    if current:
        push(current)
    return chunks

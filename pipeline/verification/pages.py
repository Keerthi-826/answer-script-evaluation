"""Find which booklet pages an answer was written on, by matching its text against the saved page OCR.

Agent 1's mapping does not record page numbers, and its prompt is left unchanged; the page OCR is saved
per page (``ocr.json``), so the answer text is located in it. Used to give agent 4 the right page images.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

CHUNK_WORDS = 6
MIN_HITS = 2
MIN_SHARE = 0.12
RELATIVE = 0.4


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def _chunks(answer: str) -> list[str]:
    words = _norm(answer).split()
    chunks = [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]
    return [c for c in chunks if len(c) >= 12]


def pages_for_answer(answer: str, pages: list[str]) -> list[int]:
    """1-based page numbers whose text contains enough of the answer, in order."""
    chunks = _chunks(answer)
    if not chunks:
        return []
    normed = [_norm(p) for p in pages]
    hits = [sum(1 for c in chunks if c in page or fuzz.partial_ratio(c, page) >= 90) for page in normed]
    best = max(hits, default=0)
    floor = 1 if len(chunks) <= 3 else MIN_HITS
    keep = max(floor, RELATIVE * best)  # generic phrases match other pages a little; the real pages match most
    return [n for n, h in enumerate(hits, start=1) if best and h >= keep and h / len(chunks) >= MIN_SHARE / 2]

"""Read the teacher's marking scheme (answer key) and line it up with the question paper.

The key is plain text with model answers, split into parts and units. Its numbering does
not always match the paper (the key's Part A is ``Q1``..``Q5``, the paper's is
``a)``..``e)``) and its wording can differ, so each key block is matched to a question by
text similarity within the same part, with the numbering only as a tie-breaker.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from rapidfuzz import fuzz

from pipeline.mapping_parser import _PART, _UNIT, QAItem, _norm_text

CONFIRM_BELOW = 70.0  # an alignment scoring lower is shown to the teacher to confirm
MIN_ALIGN = 45.0  # below this a key block is left unaligned

_KEY_HEAD = re.compile(r"^Q\s*(\d{1,2})\s*(?:\(\s*([a-hA-H])\s*\))?\s*[.:)]\s*(.*)$")
_ANSWER = re.compile(r"^\**\s*(?:Model\s+)?Answer\s*:\s*\**\s*(.*)$", re.I)
_QUESTION = re.compile(r"^\**\s*Question\s*:\s*\**\s*(.*)$", re.I)


@dataclass
class KeyBlock:
    part: str  # "A" / "B" / ""
    unit: str | None
    number: int
    letter: str  # "" when the key item has no (a)/(b)
    question: str
    answer: str

    @property
    def label(self) -> str:
        return f"Q{self.number}" + (f"({self.letter})" if self.letter else "")

    def to_dict(self) -> dict:
        return asdict(self) | {"label": self.label}


@dataclass
class Alignment:
    key_label: str
    qid: str | None
    score: float
    needs_confirmation: bool
    by_number: bool  # the numbering agreed with the match

    def to_dict(self) -> dict:
        return asdict(self)


def read_key_text(source: str | Path | bytes, filename: str = "") -> str:
    """Return the key's text from a .txt/.md or a text-based PDF (path or raw bytes)."""
    if isinstance(source, (str, Path)) and Path(source).exists():
        name = str(source)
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        name, data = filename, source
    else:
        return str(source)  # already text
    if name.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        import fitz

        with fitz.open(stream=data, filetype="pdf") as pdf:
            return "\n".join(page.get_text("text") for page in pdf)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_key(text: str) -> list[KeyBlock]:
    part, unit = "", None
    blocks: list[KeyBlock] = []
    cur: dict | None = None
    section = "question"  # or "answer"

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            blocks.append(
                KeyBlock(
                    part=cur["part"],
                    unit=cur["unit"],
                    number=cur["number"],
                    letter=cur["letter"],
                    question=" ".join(" ".join(cur["question"]).split()),
                    answer="\n".join(cur["answer"]).strip(),
                )
            )
        cur = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if cur is not None and section == "answer":
                cur["answer"].append("")
            continue
        if len(line) < 90 and (m := _PART.match(line)) and not _KEY_HEAD.match(line):
            flush()
            part, unit = m.group(1).upper(), None
            continue
        if len(line) < 40 and (m := _UNIT.match(line)):
            flush()
            unit = m.group(1).upper()
            continue
        if m := _KEY_HEAD.match(line):
            flush()
            cur = {
                "part": part,
                "unit": unit,
                "number": int(m.group(1)),
                "letter": (m.group(2) or "").lower(),
                "question": [m.group(3)] if m.group(3) else [],
                "answer": [],
            }
            section = "question"
            continue
        if cur is None:
            continue
        if m := _ANSWER.match(line):
            section = "answer"
            if m.group(1):
                cur["answer"].append(m.group(1))
            continue
        if section == "question":
            m = _QUESTION.match(line)
            cur["question"].append(m.group(1) if m else line)
        else:
            cur["answer"].append(line)
    flush()
    return blocks


def align_key(blocks: list[KeyBlock], items: list[QAItem]) -> list[Alignment]:
    """Assign each key block to at most one question; each question gets at most one block."""
    by_part: dict[str, list[QAItem]] = {}
    for item in items:
        by_part.setdefault(item.part, []).append(item)

    pairs: list[tuple[float, int, QAItem, bool]] = []
    for bi, block in enumerate(blocks):
        candidates = by_part.get(block.part) or items
        for position, item in enumerate(candidates):
            text_score = fuzz.token_set_ratio(_norm_text(block.question), _norm_text(item.question))
            if block.part == "A":
                by_number = position == block.number - 1
            else:
                by_number = item.number == f"{block.number}{block.letter}"
            pairs.append((min(100.0, text_score + (10 if by_number else 0)), bi, item, by_number))

    pairs.sort(key=lambda p: (-p[0], p[1]))
    chosen: dict[int, Alignment] = {}
    taken: set[str] = set()
    for score, bi, item, by_number in pairs:
        if bi in chosen or item.qid in taken or score < MIN_ALIGN:
            continue
        chosen[bi] = Alignment(
            key_label=blocks[bi].label,
            qid=item.qid,
            score=round(score, 1),
            needs_confirmation=score < CONFIRM_BELOW,
            by_number=by_number,
        )
        taken.add(item.qid)
    return [
        chosen.get(bi) or Alignment(blocks[bi].label, None, 0.0, True, False)
        for bi in range(len(blocks))
    ]

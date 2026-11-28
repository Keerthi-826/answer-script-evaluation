"""Save each stage's output to disk so agents 2 and 3 can re-run without redoing OCR.

Layout (see docs/AGENTS_2_3_PLAN.md section 3.2):

    data/exams/<exam_id>/questions.json
    data/jobs/<job_id>/ocr.json, mapping.md, items.json, ...
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parent.parent / "data")

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _safe(identifier: str) -> str:
    if not _SAFE_ID.match(identifier):
        raise ValueError(f"Unsafe identifier: {identifier!r}")
    return identifier


def job_dir(job_id: str, base: Path | None = None) -> Path:
    path = (base or DATA_DIR) / "jobs" / _safe(job_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def exam_dir(exam_id: str, base: Path | None = None) -> Path:
    path = (base or DATA_DIR) / "exams" / _safe(exam_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def exam_id_for(question_text: str) -> str:
    """Stable id for a question paper: hash of its whitespace-normalised OCR text."""
    normalised = " ".join(question_text.split()).lower()
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()[:12]


def save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


EXAM_MATCH_MIN = 90.0  # mean question-text similarity (0-100) for two papers to be "the same exam"


def find_matching_exam(questions: list[dict[str, Any]], base: Path | None = None) -> str | None:
    """Id of a saved exam whose questions are the same paper (same ids, near-identical text).

    The exam id is a hash of the question paper's OCR text, which can differ slightly
    between two uploads of the same paper. Matching on the parsed questions lets the second
    upload reuse the first one's rubrics.
    """
    from rapidfuzz import fuzz

    root = (base or DATA_DIR) / "exams"
    if not root.exists() or not questions:
        return None
    wanted = [(q["qid"], " ".join(str(q.get("question", "")).lower().split())) for q in questions]
    for folder in sorted(root.iterdir()):
        path = folder / "questions.json"
        if not path.exists():
            continue
        try:
            saved = load_json(path)["questions"]
        except (OSError, ValueError, KeyError):
            continue
        have = [(q["qid"], " ".join(str(q.get("question", "")).lower().split())) for q in saved]
        if [q for q, _ in have] != [q for q, _ in wanted]:
            continue
        scores = [fuzz.token_set_ratio(a, b) for (_, a), (_, b) in zip(wanted, have)]
        if sum(scores) / len(scores) >= EXAM_MATCH_MIN:
            return folder.name
    return None

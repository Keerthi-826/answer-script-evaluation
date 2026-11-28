"""Agent 4, step 1: choose which graded questions get a second look. Pure code, no model.

A question is selected when the grader was unsure (flags), when an attempted answer got a low
mark (the biggest silent error in the real-data runs), when it needs the page image (diagrams),
or when it falls in a small random audit sample used to estimate how often unflagged questions
are wrong.
"""

from __future__ import annotations

import random
from typing import Any

# The grader raised these itself: it was unsure of its own work.
UNSURE_FLAGS = frozenset({
    "unverified_quote", "unsourced_alternative", "alternative_credit", "items_rechecked", "items_recovered",
    "boundary", "mapping_uncertain", "ocr_uncertain", "long_answer_truncated", "or_mixed",
    "grading_failed", "no_rubric", "decision_table_incomplete", "capped_by_structure",
})
VISUAL_FLAGS = frozenset({"diagram_question", "diagram_credited"})
LOW_SHARE = 0.5  # an attempted answer marked below this share of the maximum is looked at
AUDIT_SHARE = 0.2


def reasons_for(question: dict[str, Any]) -> list[str]:
    """Why a question must be verified (empty list: no reason; it may still be audited)."""
    if question.get("status") != "graded":
        return []
    reasons: list[str] = []
    maximum = float(question.get("max_marks") or 0)
    if maximum and float(question.get("awarded", 0)) < LOW_SHARE * maximum:
        reasons.append("low_score_on_attempt")
    flags = set(question.get("flags", []))
    reasons += sorted(f"flag:{f}" for f in flags & UNSURE_FLAGS)
    reasons += sorted(f"visual:{f}" for f in flags & VISUAL_FLAGS)
    return reasons


def select_questions(
    questions: list[dict[str, Any]], audit_share: float = AUDIT_SHARE, seed: int = 0, everything: bool = False
) -> list[dict[str, Any]]:
    """Return ``[{"qid", "reasons", "audit"}]`` in paper order. Unattempted questions are never selected.

    ``everything`` selects every graded question (Phase 6.2 showed this beats a flag-based selection: the
    verifier's own disagreement is the best signal, and a re-grade costs under a minute a question). The
    reasons are still recorded so the teacher can see why the grader was unsure.
    """
    chosen: list[dict[str, Any]] = []
    rest: list[str] = []
    for q in questions:
        if q.get("status") != "graded":
            continue
        reasons = reasons_for(q)
        if everything:
            chosen.append({"qid": q["qid"], "reasons": reasons or ["full_check"], "audit": False})
        elif reasons:
            chosen.append({"qid": q["qid"], "reasons": reasons, "audit": False})
        else:
            rest.append(q["qid"])
    if rest and audit_share > 0:
        count = max(1, round(len(rest) * audit_share))
        picked = set(random.Random(seed).sample(rest, min(count, len(rest))))
        chosen += [{"qid": qid, "reasons": ["audit_sample"], "audit": True} for qid in rest if qid in picked]
    order = {q["qid"]: n for n, q in enumerate(questions)}
    return sorted(chosen, key=lambda c: order[c["qid"]])

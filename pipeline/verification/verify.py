"""Assemble ``verification.json`` and apply a teacher's decisions.

The grader's ``evaluation.json`` is never edited: policy marks and teacher decisions are layered on top
of it when the scorecard is shown (``effective_evaluation``), and each mark records where it came from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline import storage
from pipeline.evaluation.scoring import compute_totals

from . import reconcile

PROMPT_VERSION = "verify-v1"


def build_verification(
    evaluation: dict[str, Any], selections: list[dict[str, Any]], regrades: dict[str, dict[str, Any]],
    visions: dict[str, dict[str, Any]], *, policy: str = "flag_only", model: str = "gemma3:4b",
) -> dict[str, Any]:
    by_qid = {q["qid"]: q for q in evaluation["questions"]}
    results = [
        reconcile.reconcile_question(by_qid[s["qid"]], s, regrades.get(s["qid"]), visions.get(s["qid"]), policy)
        for s in selections if s["qid"] in by_qid
    ]
    return {
        "job_id": evaluation.get("job_id", ""), "exam_id": evaluation.get("exam_id", ""),
        "model": model, "prompt_version": PROMPT_VERSION, "policy": policy,
        "questions": results, "script": reconcile.script_summary(results),
    }


# ---------------------------------------------------------------- teacher decisions (kept apart from the machine output)

def load_decisions(folder: Path) -> dict[str, dict[str, Any]]:
    path = folder / "decisions.json"
    return storage.load_json(path) if path.exists() else {}


def save_decision(folder: Path, qid: str, awarded: float, max_marks: float, reason: str = "") -> dict[str, Any]:
    if not 0 <= awarded <= max_marks:
        raise ValueError(f"awarded must be between 0 and {max_marks:g}")
    if round(awarded * 2) != awarded * 2:
        raise ValueError("marks go in steps of 0.5")
    decisions = load_decisions(folder)
    decisions[qid] = {"awarded": float(awarded), "reason": reason}
    storage.save_json(folder / "decisions.json", decisions)
    return decisions[qid]


def remove_decision(folder: Path, qid: str) -> None:
    decisions = load_decisions(folder)
    if decisions.pop(qid, None) is not None:
        storage.save_json(folder / "decisions.json", decisions)


def effective_evaluation(
    evaluation: dict[str, Any], verification: dict[str, Any] | None, decisions: dict[str, Any], items: list[Any]
) -> dict[str, Any]:
    """The scorecard to show: the grader's marks, then the policy's mark, then the teacher's decision.

    Every question records where its mark came from; the totals are recomputed with the OR rule.
    """
    policy_marks = {r["qid"]: r["final_awarded"] for r in (verification or {}).get("questions", [])}
    questions = []
    for q in evaluation["questions"]:
        q = dict(q)
        q["grader_awarded"] = q["awarded"]
        source = "grader"
        if q["qid"] in policy_marks and policy_marks[q["qid"]] != q["awarded"]:
            q["awarded"], source = policy_marks[q["qid"]], "verifier_policy"
        if q["qid"] in decisions:
            q["awarded"], source = decisions[q["qid"]]["awarded"], "teacher"
        q["mark_source"] = source
        questions.append(q)
    totals = compute_totals(questions, items)
    counted = set(totals["counted_qids"])
    for q in questions:
        q["counted"] = q["qid"] in counted
    return {**evaluation, "questions": questions, **totals}

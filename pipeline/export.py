"""Export an evaluation as CSV (opens in Excel; the JSON export is the evaluation itself)."""

from __future__ import annotations

import csv
import io
from typing import Any

COLUMNS = ["qid", "part", "question", "status", "counted", "max_marks", "awarded", "flags", "justification"]
# added when the script was verified (agent 4); ``awarded`` is then the mark in force: grader, policy or teacher
VERIFIED_COLUMNS = ["grader_awarded", "mark_source", "verifier_awarded", "agreement", "needs_review", "review_reasons",
                    "teacher_reason"]


def evaluation_to_csv(
    evaluation: dict[str, Any],
    verification: dict[str, Any] | None = None,
    decisions: dict[str, Any] | None = None,
) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    verified = verification is not None
    by_qid = {r["qid"]: r for r in (verification or {}).get("questions", [])}
    decisions = decisions or {}
    writer.writerow(COLUMNS + (VERIFIED_COLUMNS if verified else []))
    for q in evaluation.get("questions", []):
        row = [
            q.get("qid", ""), q.get("part", ""), q.get("question", ""), q.get("status", ""),
            "yes" if q.get("counted") else "no", q.get("max_marks", ""), q.get("awarded", ""),
            "; ".join(q.get("flags", [])), q.get("justification", ""),
        ]
        if verified:
            v = by_qid.get(q.get("qid"), {})
            verifier = v.get("verifier_awarded")
            row += [
                q.get("grader_awarded", q.get("awarded", "")), q.get("mark_source", "grader"),
                "" if verifier is None else verifier, v.get("agreement", ""),
                "yes" if v.get("needs_review") else "no", "; ".join(v.get("reasons", [])),
                decisions.get(q.get("qid"), {}).get("reason", ""),
            ]
        writer.writerow(row)
    writer.writerow([])
    totals = evaluation.get("totals", {})
    for key, value in totals.items():
        writer.writerow([f"total {key}", "", "", "", "", "", value])
    for flag in evaluation.get("flags", []):
        writer.writerow(["exam flag", "", flag])
    if verified:
        script = verification.get("script", {})
        writer.writerow(["verification confidence", "", "", "", "", "", script.get("confidence", "")])
        writer.writerow(["review queue", "", "; ".join(script.get("review_queue", []))])
    return "﻿" + out.getvalue()  # BOM so Excel reads the UTF-8 correctly

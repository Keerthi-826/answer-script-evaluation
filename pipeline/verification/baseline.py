"""Phase 6.0: how well do the existing flags already point at the questions that are wrong?

A question is "wrong" when the system and the teacher differ by 1 mark or more. The numbers printed
here are the bar that the Gemma re-grade has to beat (docs/PROJECT_SUMMARY_AND_AGENT4_PLAN.md, 2.10).
Run: python -m pipeline.verification.baseline S06 S32 S43 S42
"""

from __future__ import annotations

import argparse
from typing import Any

from pipeline import realdata, storage
from pipeline.verification.select import select_questions

WRONG_BY = 1.0


def measure(scripts: list[str], audit_share: float = 0.0, seed: int = 0) -> dict[str, Any]:
    teacher = realdata.load_teacher()
    rows: list[dict[str, Any]] = []
    for sid in scripts:
        ev = storage.load_json(realdata.script_dir(sid) / "evaluation_current.json")
        picked = {c["qid"]: c for c in select_questions(ev["questions"], audit_share, seed)}
        for r in realdata.compare_marks({q["qid"]: q for q in ev["questions"]}, teacher[sid]["marks"]):
            if r["kind"] != "both":
                continue
            rows.append({"script": sid, "qid": r["qid"], "error": r["error"], "wrong": abs(r["error"]) >= WRONG_BY,
                         "queued": r["qid"] in picked, "reasons": picked.get(r["qid"], {}).get("reasons", [])})
    wrong = [r for r in rows if r["wrong"]]
    queued = [r for r in rows if r["queued"]]
    hit = [r for r in wrong if r["queued"]]
    return {
        "questions": len(rows), "wrong": len(wrong), "queued": len(queued), "wrong_caught": len(hit),
        "recall": round(len(hit) / len(wrong), 2) if wrong else None,
        "review_load": round(len(queued) / len(rows), 2) if rows else None,
        "precision": round(len(hit) / len(queued), 2) if queued else None,
        "missed": [(r["script"], r["qid"], r["error"]) for r in wrong if not r["queued"]],
        "false_alarms": [(r["script"], r["qid"], r["reasons"]) for r in queued if not r["wrong"]],
        "caught": [(r["script"], r["qid"], r["error"], r["reasons"]) for r in hit],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scripts", nargs="+")
    parser.add_argument("--audit", type=float, default=0.0)
    args = parser.parse_args()
    out = measure(args.scripts, args.audit)
    for key, value in out.items():
        if isinstance(value, list):
            print(f"{key}:")
            for v in value:
                print("   ", v)
        else:
            print(f"{key}: {value}")

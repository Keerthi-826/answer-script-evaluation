"""Phase 6.2 measurement: does the verifier's disagreement point at the questions the teachers marked differently?

A question is "wrong" when the system and the teacher differ by 1 mark or more. Strategies compared:

  cheap       the Phase 6.0 baseline: grader flags plus "attempted and under 50%"
  gemma_all   Gemma disputes the grader's mark (on every question it re-graded)
  design      the planned design: cheap selection, then only the ones Gemma also disputes are queued
  union       cheap selection OR a Gemma dispute

and the effect of each disagreement policy on the error against the teacher.
Run: python -m pipeline.verification.experiment S06 S32 S43 S42
"""

from __future__ import annotations

import argparse
import statistics
from typing import Any

from pipeline import realdata, storage
from pipeline.evaluation.scoring import round_half

from . import reconcile
from .select import reasons_for

WRONG_BY = 1.0


def build_rows(scripts: list[str]) -> list[dict[str, Any]]:
    teacher = realdata.load_teacher()
    rows: list[dict[str, Any]] = []
    for sid in scripts:
        folder = realdata.script_dir(sid)
        ev = storage.load_json(folder / "evaluation_current.json")
        path = folder / "verify_regrade.json"
        gem = storage.load_json(path)["results"] if path.exists() else {}
        for q in ev["questions"]:
            t = teacher[sid]["marks"].get(q["qid"])
            g = gem.get(q["qid"])
            if q["status"] != "graded" or t is None or not g or g.get("status") != "graded":
                continue
            delta, status = reconcile.agreement(q["awarded"], g["awarded"], q["max_marks"])
            rows.append({
                "script": sid, "qid": q["qid"], "max": q["max_marks"], "teacher": t, "grader": q["awarded"],
                "gemma": g["awarded"], "delta": delta, "status": status, "cheap": bool(reasons_for(q)),
                "reasons": reasons_for(q), "wrong": abs(q["awarded"] - t) >= WRONG_BY,
            })
    return rows


def score(rows: list[dict[str, Any]], queued: list[bool]) -> dict[str, Any]:
    wrong = [r for r, k in zip(rows, queued) if r["wrong"]]
    caught = sum(1 for r, k in zip(rows, queued) if r["wrong"] and k)
    total_wrong = sum(r["wrong"] for r in rows)
    count = sum(queued)
    return {
        "queued": count, "load": round(count / len(rows), 2) if rows else None,
        "recall": round(caught / total_wrong, 2) if total_wrong else None,
        "precision": round(caught / count, 2) if count else None, "wrong_caught": f"{caught}/{total_wrong}",
    }


def policy_error(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    """Mean absolute error against the teacher if the policy were applied to every dispute."""
    errors = []
    for r in rows:
        mark = reconcile.apply_policy(r["grader"], r["gemma"], r["status"], policy)
        errors.append(abs(mark - r["teacher"]))
    return {"mae": round(statistics.mean(errors), 3), "within_1": round(sum(e <= 1 for e in errors) / len(errors), 2)}


def analyse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    disputed = [r["status"] == "disputed" for r in rows]
    cheap = [r["cheap"] for r in rows]
    strategies = {
        "cheap": cheap, "gemma_all": disputed,
        "design": [a and b for a, b in zip(cheap, disputed)], "union": [a or b for a, b in zip(cheap, disputed)],
    }
    both = [r for r in rows if r["status"] == "disputed"]
    closer = {"gemma": sum(abs(r["gemma"] - r["teacher"]) < abs(r["grader"] - r["teacher"]) for r in both),
              "grader": sum(abs(r["gemma"] - r["teacher"]) > abs(r["grader"] - r["teacher"]) for r in both),
              "tie": sum(abs(r["gemma"] - r["teacher"]) == abs(r["grader"] - r["teacher"]) for r in both)}
    return {
        "questions": len(rows), "wrong": sum(r["wrong"] for r in rows),
        "gemma_mae_vs_teacher": round(statistics.mean(abs(r["gemma"] - r["teacher"]) for r in rows), 3),
        "grader_mae_vs_teacher": round(statistics.mean(abs(r["grader"] - r["teacher"]) for r in rows), 3),
        "agreement": {s: sum(r["status"] == s for r in rows) for s in ("agree", "minor", "disputed")},
        "closer_to_teacher_on_disputes": closer,
        "strategies": {name: score(rows, flags) for name, flags in strategies.items()},
        "policies": {p: policy_error(rows, p) for p in reconcile.POLICIES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scripts", nargs="+")
    args = parser.parse_args()
    data = build_rows(args.scripts)
    result = analyse(data)
    for key, value in result.items():
        print(f"{key}: {value}")
    print("\nper question (teacher / grader / gemma):")
    for r in data:
        mark = "WRONG" if r["wrong"] else "     "
        print(f"  {r['script']} {r['qid']:5} {r['teacher']:>4g} / {r['grader']:>4g} / {r['gemma']:>4g}  "
              f"{r['status']:9} {mark} {'cheap' if r['cheap'] else ''}")

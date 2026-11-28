"""Agent 4, step 2: an independent re-grade by a different model (Gemma 3 4B).

The verifier receives exactly what the grader received (question, rubric, textbook evidence, answer) and
never sees the grader's verdicts or marks, so it cannot just agree with them. It runs through the same
``grader.grade_item`` path, so quote checking, partial credit and the full-credit rule are identical and the two
marks are on one scale.

CLI for the real scripts: python -m pipeline.verification.regrade S06 S32 S43 S42 [--only A-a B-5]
Results are saved per question to data/real/<id>/verify_regrade.json, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable

from pipeline import storage
from pipeline.evaluation import grader
from pipeline.evaluation.rubric import Rubric

DEFAULT_MODEL = "gemma3:4b"


def summarise(result: dict[str, Any]) -> dict[str, Any]:
    """The part of a grade_item result that the verification output keeps."""
    return {
        "awarded": result["awarded"], "status": result["status"], "flags": result["flags"],
        "justification": result.get("justification", ""),
        "criteria": [{"id": c["id"], "verdict": c["verdict"], "awarded": c["awarded"], "quote": c.get("quote", ""),
                      "items": [i["name"] for i in c.get("items", [])]} for c in result.get("criteria", [])],
        "model": result.get("model", ""),
    }


def regrade_questions(
    items: list[Any], rubrics_payload: dict[str, Any], qids: list[str], *, kb: Any | None,
    llm_call: grader.LLMCall, model: str = DEFAULT_MODEL, resume: dict[str, dict[str, Any]] | None = None,
    progress: Callable[[str, dict[str, Any], int, int], None] | None = None,
    checkpoint: Callable[[dict[str, dict[str, Any]]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    rubrics = {r["qid"]: Rubric.from_dict(r) for r in rubrics_payload.get("rubrics", [])}
    wanted = set(qids)
    out: dict[str, dict[str, Any]] = dict(resume or {})
    todo = [i for i in items if i.qid in wanted]
    for position, item in enumerate(todo, start=1):
        if item.qid in out:
            continue
        result = grader.grade_item(item, rubrics.get(item.qid), kb=kb, llm_call=llm_call, model=model)
        out[item.qid] = summarise(result)
        if checkpoint:
            checkpoint(out)
        if progress:
            progress(item.qid, out[item.qid], position, len(todo))
    return out


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Gemma re-grade of graded questions on the real scripts.")
    parser.add_argument("scripts", nargs="+")
    parser.add_argument("--only", nargs="*", help="question ids; default: every question the grader graded")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    args = parser.parse_args()

    import app as app_module
    from pipeline import realdata
    from pipeline.evaluation.evaluate import items_from_saved
    from pipeline.evaluation.rubric import load_rubrics
    from pipeline.retrieval.search import KnowledgeBase

    url = app_module.DEFAULT_OLLAMA_URL
    call = grader.default_llm_call(args.model, url)
    for sid in args.scripts:
        folder = realdata.script_dir(sid)
        saved = storage.load_json(folder / "items.json")
        evaluation = storage.load_json(folder / "evaluation_current.json")
        qids = args.only or [q["qid"] for q in evaluation["questions"] if q["status"] == "graded"]
        path = folder / "verify_regrade.json"
        resume = storage.load_json(path)["results"] if path.exists() else {}
        started = time.time()
        regrade_questions(
            items_from_saved(saved), load_rubrics(saved["exam_id"]), qids,
            kb=KnowledgeBase(args.kb, ollama_url=url), llm_call=call, model=args.model, resume=resume,
            checkpoint=lambda out, p=path: storage.save_json(p, {"model": args.model, "results": out}),
            progress=lambda qid, r, i, n: print(
                f"{sid} [{i}/{n}] {qid:5} verifier={r['awarded']:g} {','.join(r['flags'])} "
                f"({(time.time() - started) / 60:.1f} min)", flush=True),
        )
        print(f"{sid}: done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    _cli()

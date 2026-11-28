"""Evaluate one answer script: grade every question, then add up the totals.

Usage:
    python -m pipeline.evaluation.evaluate --questions QP.txt --answers student.json [--student strong]
    python -m pipeline.evaluation.evaluate --job <job_id>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable

from pipeline import storage
from pipeline.mapping_parser import QAItem, parse_question_paper

from . import grader
from .rubric import Rubric, load_rubrics
from .scoring import compute_totals


def items_from_saved(data: dict[str, Any]) -> list[QAItem]:
    fields = QAItem.__dataclass_fields__
    return [QAItem(**{k: v for k, v in i.items() if k in fields}) for i in data["items"]]


def evaluate_script(
    items: list[QAItem],
    rubrics_payload: dict[str, Any],
    *,
    kb: Any | None = None,
    llm_call: grader.LLMCall,
    model: str = "",
    job_id: str = "",
    exam_id: str = "",
    boundary_marks: tuple[float, ...] = (),
    resume: list[dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any], int, int], None] | None = None,
    checkpoint: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    rubrics = {r["qid"]: Rubric.from_dict(r) for r in rubrics_payload.get("rubrics", [])}
    done = {r["qid"]: r for r in (resume or []) if r.get("status") != "grading_failed"}
    results: list[dict[str, Any]] = []
    for position, item in enumerate(items, start=1):
        result = done.get(item.qid) or grader.grade_item(
            item, rubrics.get(item.qid), kb=kb, llm_call=llm_call, model=model
        )
        results.append(result)
        if checkpoint:
            checkpoint(results)
        if progress:
            progress(result, position, len(items))
    totals = compute_totals(results, items, boundary_marks)
    counted = set(totals["counted_qids"])
    for r in results:
        r["counted"] = r["qid"] in counted
    return {
        "job_id": job_id,
        "exam_id": exam_id or rubrics_payload.get("exam_id", ""),
        "questions": results,
        **totals,
        "model": model,
        "prompt_version": grader.PROMPT_VERSION,
        "rubric_prompt_version": rubrics_payload.get("prompt_version", ""),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Grade an answer script.")
    parser.add_argument("--job", help="job id with saved items.json")
    parser.add_argument("--questions", help="question paper text (with --answers)")
    parser.add_argument("--answers", help="JSON file {student: {qid: answer}} or {qid: answer}")
    parser.add_argument("--student", help="student key inside --answers")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    parser.add_argument("--no-kb", action="store_true")
    parser.add_argument("--model", default=grader.DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--boundary", type=float, nargs="*", default=[])
    parser.add_argument("--out", help="where to write evaluation.json")
    args = parser.parse_args()

    import json

    if args.job:
        saved = storage.load_json(storage.job_dir(args.job) / "items.json")
        items = items_from_saved(saved)
        exam_id = saved.get("exam_id", "")
        out = Path(args.out) if args.out else storage.job_dir(args.job) / "evaluation.json"
        job_id = args.job
        if not exam_id:
            raise SystemExit("items.json has no exam_id; re-run the job or pass --questions/--answers")
    else:
        text = Path(args.questions).read_text(encoding="utf-8")
        items = parse_question_paper(text)
        exam_id = storage.exam_id_for(text)
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
        if args.student:
            answers = answers[args.student]
        for item in items:
            item.answer = answers.get(item.qid, "")
            item.match_score = 100.0
        job_id = args.student or "adhoc"
        out = Path(args.out) if args.out else storage.exam_dir(exam_id) / f"evaluation_{job_id}.json"

    if args.only:
        for item in items:
            if item.qid not in set(args.only):
                item.answer = ""  # skipped: reported as not attempted
    payload = load_rubrics(exam_id)
    if not payload:
        raise SystemExit(f"No rubrics for exam {exam_id}: run pipeline.evaluation.rubric first.")
    kb = None
    if not args.no_kb:
        from pipeline.retrieval.search import KnowledgeBase

        kb = KnowledgeBase(args.kb, ollama_url=args.ollama_url)

    started = time.time()

    def show(r: dict[str, Any], position: int, total: int) -> None:
        flags = ",".join(r["flags"])
        print(f"[{position}/{total}] {r['qid']:5} {r['status']:13} {r['awarded']:>4g}/{r['max_marks']:g}  "
              f"{flags}  ({time.time() - started:.0f}s)", flush=True)

    evaluation = evaluate_script(
        items, payload, kb=kb, llm_call=grader.default_llm_call(args.model, args.ollama_url),
        model=args.model, job_id=job_id, exam_id=exam_id,
        boundary_marks=tuple(args.boundary), progress=show,
    )
    storage.save_json(out, evaluation)
    t = evaluation["totals"]
    print(f"\nTotals: {t}  flags={evaluation['flags']}  -> {out}  ({(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    _cli()

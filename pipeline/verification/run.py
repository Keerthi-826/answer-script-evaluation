"""Run agent 4 on one graded script: Gemma re-grade, page-image diagram check, reconcile, save.

Used by the web job (after the scorecard has been published, so the teacher can already read the marks) and by the
"verify again" endpoint. Progress goes out through ``publish(event, **data)``, like the grading step.

Events: verification_started, question_verified, vision_checked, verification_done.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from pipeline import storage
from pipeline.evaluation import grader
from pipeline.evaluation.rubric import Rubric
from pipeline.mapping_parser import QAItem

from . import reconcile, regrade, verify, vision
from .pages import pages_for_answer
from .select import select_questions

Publish = Callable[..., None]


def run_verification(
    *,
    job_id: str,
    evaluation: dict[str, Any],
    items: list[QAItem],
    rubrics_payload: dict[str, Any],
    answer_pages: list[str],
    answer_pdf: Path | None,
    ollama_url: str,
    verifier_model: str = regrade.DEFAULT_MODEL,
    vision_model: str = vision.DEFAULT_MODEL,
    kb: Any | None = None,
    policy: str = "flag_only",
    publish: Publish,
    llm_call: grader.LLMCall | None = None,
    vision_call: vision.VisionCall | None = None,
    folder: Path | None = None,
) -> dict[str, Any]:
    folder = folder or storage.job_dir(job_id)
    by_qid = {q["qid"]: q for q in evaluation["questions"]}
    answers = {i.qid: i.answer for i in items}
    rubrics = {r["qid"]: Rubric.from_dict(r) for r in rubrics_payload.get("rubrics", [])}
    selections = select_questions(evaluation["questions"], everything=True)
    qids = [s["qid"] for s in selections]
    publish("verification_started", total=len(qids), model=verifier_model, policy=policy)

    def progress(qid: str, result: dict[str, Any], position: int, total: int) -> None:
        question = by_qid[qid]
        if result.get("status") == "graded":
            delta, status = reconcile.agreement(float(question["awarded"]), float(result["awarded"]),
                                                float(question.get("max_marks") or 0))
        else:
            delta, status = 0.0, "not_checked"
        publish("question_verified", qid=qid, grader_awarded=question["awarded"],
                verifier_awarded=result["awarded"] if status != "not_checked" else None,
                agreement=status, delta=delta, index=position, total=total)

    regrades = regrade.regrade_questions(
        items, rubrics_payload, qids, kb=kb, llm_call=llm_call or grader.default_llm_call(verifier_model, ollama_url),
        model=verifier_model, progress=progress)
    # a verifier that could not grade a question says nothing about it: it is "not checked", not a zero
    regrades = {qid: r for qid, r in regrades.items() if r.get("status") == "graded"}

    visions = _check_diagrams(
        evaluation, rubrics, answers, answer_pages, answer_pdf, ollama_url, vision_model, vision_call, publish)

    verification = verify.build_verification(
        evaluation, selections, regrades, visions, policy=policy, model=verifier_model)
    verification["vision_model"] = vision_model
    for entry in verification["questions"]:  # what the review screen shows next to the two marks
        qid = entry["qid"]
        entry["question"] = by_qid[qid].get("question", "")
        entry["answer"] = answers.get(qid, "")
        entry["grader_justification"] = by_qid[qid].get("justification", "")
        entry["answer_pages"] = pages_for_answer(answers.get(qid, ""), answer_pages)
    storage.save_json(folder / "verification.json", verification)
    publish("verification_done", verification=verification)
    return verification


def _check_diagrams(
    evaluation: dict[str, Any], rubrics: dict[str, Rubric], answers: dict[str, str], answer_pages: list[str],
    answer_pdf: Path | None, ollama_url: str, vision_model: str, vision_call: vision.VisionCall | None,
    publish: Publish,
) -> dict[str, dict[str, Any]]:
    candidates = [q for q in evaluation["questions"]
                  if q["status"] == "graded" and vision.diagram_criteria(rubrics.get(q["qid"]))]
    if not candidates:
        return {}
    if answer_pdf is None or not answer_pdf.exists():
        publish("status", message="The answer booklet PDF was not saved for this job, so drawn diagrams were not checked.")
        return {}
    call = vision_call or vision.default_vision_call(vision_model, ollama_url)
    out: dict[str, dict[str, Any]] = {}
    for question in candidates:
        qid = question["qid"]
        try:
            shown = vision.pages_to_show(pages_for_answer(answers.get(qid, ""), answer_pages), len(answer_pages))
            images = vision.render_pages(answer_pdf, shown)
            check = vision.check_diagram(question["question"], rubrics[qid], images, call)
            check["pages"] = shown
            out[qid] = vision.with_mark(question, rubrics[qid], answers.get(qid, ""), check)
        except Exception as exc:  # one unreadable page must not stop the rest
            publish("status", message=f"Diagram check skipped for {qid}: {exc}")
            continue
        publish("vision_checked", qid=qid, drawn=out[qid].get("drawn"), awarded=out[qid].get("awarded"),
                grader_awarded=question["awarded"])
    return out

"""Run the app's own OCR on scanned answer booklets and save each page as it is done.

Used to test the pipeline on real scripts: python -m pipeline.realdata ocr S06 S32 S43
Pages are saved to data/real/<id>/ocr.json after every page, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

import app as app_module
from pipeline import storage
from pipeline.evaluation import grader
from pipeline.evaluation.evaluate import evaluate_script, items_from_saved
from pipeline.evaluation.rubric import load_rubrics
from pipeline.mapping_parser import parse_mapping

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "docs" / "scripts"
QUESTION_PAPER = ROOT / "tests" / "fixtures" / "QP.txt"
TEACHER_MARKS = ROOT / "tests" / "fixtures" / "real_teacher_marks.json"


def find_pdf(script_id: str) -> Path:
    found = sorted(SCRIPTS.glob(f"*{script_id}.pdf"))
    if not found:
        raise FileNotFoundError(f"No scripts/*{script_id}.pdf")
    return found[0]


def ocr_script(script_id: str, model: str, ollama_url: str, width: int = 1400, height: int = 1800) -> list[str]:
    folder = storage.DATA_DIR / "real" / script_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ocr.json"
    pages: list[str] = storage.load_json(path)["pages"] if path.exists() else []
    with fitz.open(find_pdf(script_id)) as pdf:
        total = len(pdf)
        for index in range(len(pages), total):
            started = time.time()
            pix = pdf[index].get_pixmap(
                matrix=fitz.Matrix(app_module.PDF_RENDER_SCALE, app_module.PDF_RENDER_SCALE), alpha=False
            )
            image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            try:
                text = app_module.transcribe_page(image, model, ollama_url)
            except (RuntimeError, Exception) as exc:  # keep going; the page is marked failed
                text = "[OCR FAILED]"
                print(f"  page {index + 1} failed: {exc}", flush=True)
            pages.append(text)
            storage.save_json(path, {"script": script_id, "model": model, "pages": pages})
            print(f"{script_id} page {index + 1}/{total}: {len(text.split())} words ({time.time() - started:.0f}s)", flush=True)
    return pages


def script_dir(script_id: str) -> Path:
    folder = storage.DATA_DIR / "real" / script_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def match_script(script_id: str, model: str, ollama_url: str) -> dict[str, Any]:
    """Agent 1's matching step on the saved OCR, then the structured parse."""
    folder = script_dir(script_id)
    pages = storage.load_json(folder / "ocr.json")["pages"]
    qp_text = QUESTION_PAPER.read_text(encoding="utf-8")
    question_text = app_module.combine_pages([qp_text], "QUESTION PAPER")
    answer_text = app_module.combine_pages(pages, "ANSWER BOOKLET")
    started = time.time()
    markdown = app_module.match_questions_and_answers(question_text, answer_text, model, ollama_url)
    storage.save_text(folder / "mapping.md", markdown)
    parsed = parse_mapping(markdown, question_text).to_dict()
    parsed["exam_id"] = storage.exam_id_for(qp_text)
    storage.save_json(folder / "items.json", parsed)
    found = sum(1 for i in parsed["items"] if i["attempted"])
    print(f"{script_id}: matched in {(time.time() - started) / 60:.1f} min; {found} answers found; "
          f"warnings={len(parsed['warnings'])}", flush=True)
    return parsed


def grade_script(script_id: str, grader_model: str, ollama_url: str, kb_id: str = "se-sommerville9-ghezzi2") -> dict[str, Any]:
    folder = script_dir(script_id)
    saved = storage.load_json(folder / "items.json")
    items = items_from_saved(saved)
    payload = load_rubrics(saved["exam_id"])
    if not payload:
        raise SystemExit("Build the rubrics first (pipeline.evaluation.rubric).")
    from pipeline.retrieval.search import KnowledgeBase

    started = time.time()
    evaluation = evaluate_script(
        items, payload, kb=KnowledgeBase(kb_id, ollama_url=ollama_url),
        llm_call=grader.default_llm_call(grader_model, ollama_url), model=grader_model,
        job_id=script_id, exam_id=saved["exam_id"],
        progress=lambda r, i, n: print(
            f"  [{i}/{n}] {r['qid']:5} {r['status']:13} {r['awarded']:>4g}/{r['max_marks']:g} {','.join(r['flags'])}",
            flush=True),
    )
    storage.save_json(folder / "evaluation.json", evaluation)
    print(f"{script_id}: graded in {(time.time() - started) / 60:.1f} min; totals {evaluation['totals']}", flush=True)
    return evaluation


# --------------------------------------------------------------------------- comparison


def _qid_order(qid: str) -> tuple[str, str]:
    return qid[0], qid[2:].rjust(3, "0")


def compare_marks(
    system: dict[str, dict[str, Any]], teacher: dict[str, float | None]
) -> list[dict[str, Any]]:
    """One record per question where the teacher or the system gave marks.

    ``system`` maps a question id to the grader's result (``awarded``, ``max_marks``,
    ``status`` ...); ``teacher`` maps it to a mark, or None when the cell was left blank.
    kind: both | missed (teacher marked it, system found no answer) |
    extra (system graded an answer the teacher did not mark).
    """
    records = []
    for qid in sorted(set(system) | set(teacher), key=_qid_order):
        t = teacher.get(qid)
        s = system.get(qid)
        attempted = bool(s) and s.get("status") == "graded"
        awarded = s["awarded"] if attempted else None
        if t is None and not attempted:
            continue
        kind = "both" if (t is not None and attempted) else ("missed" if t is not None else "extra")
        records.append({
            "qid": qid, "teacher": t, "system": awarded, "kind": kind,
            "max_marks": (s or {}).get("max_marks"),
            "error": round(awarded - t, 4) if kind == "both" else None,
            "flags": (s or {}).get("flags", []), "justification": (s or {}).get("justification", ""),
        })
    return records


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return round(num / den, 3) if den else None


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    both = [r for r in records if r["kind"] == "both"]
    base = {"missed": sum(r["kind"] == "missed" for r in records), "extra": sum(r["kind"] == "extra" for r in records)}
    if not both:
        return {"n": 0, **base}
    errors = [r["error"] for r in both]
    pct = [abs(r["error"]) / r["max_marks"] * 100 for r in both if r["max_marks"]]
    return {
        "n": len(both),
        "mae": round(statistics.mean(abs(e) for e in errors), 3),
        "bias": round(statistics.mean(errors), 3),  # > 0: the system is more generous than the teacher
        "exact": round(sum(e == 0 for e in errors) / len(errors), 3),
        "within_0.5": round(sum(abs(e) <= 0.5 for e in errors) / len(errors), 3),
        "within_1": round(sum(abs(e) <= 1 for e in errors) / len(errors), 3),
        "mae_pct_of_max": round(statistics.mean(pct), 1) if pct else None,
        "correlation": _pearson([r["teacher"] for r in both], [r["system"] for r in both]),
        **base,
    }


def load_teacher() -> dict[str, Any]:
    return json.loads(TEACHER_MARKS.read_text(encoding="utf-8"))


def build_report(scripts: list[str]) -> tuple[str, dict[str, Any]]:
    teacher = load_teacher()
    all_records: list[dict[str, Any]] = []
    sections: list[str] = []
    totals_rows: list[tuple] = []
    for sid in scripts:
        path = script_dir(sid) / "evaluation_current.json"
        if not path.exists():
            path = script_dir(sid) / "evaluation.json"
        if not path.exists():
            continue
        ev = storage.load_json(path)
        recs = compare_marks({q["qid"]: q for q in ev["questions"]}, teacher[sid]["marks"])
        for r in recs:
            r["script"] = sid
        all_records += recs
        totals_rows.append((sid, teacher[sid]["final"], ev["totals"]["overall"], ev["flags"]))
        lines = [f"### {sid}", "", "| Q | Teacher | System | Diff | Flags | System's reason |", "|---|---|---|---|---|---|"]
        for r in recs:
            t = "-" if r["teacher"] is None else f"{r['teacher']:g}"
            sy = "no answer found" if r["system"] is None else f"{r['system']:g}"
            diff = "" if r["error"] is None else f"{r['error']:+g}"
            lines.append(f"| {r['qid']} | {t} | {sy} | {diff} | {', '.join(r['flags'])} | {r['justification'][:110]} |")
        sections.append("\n".join(lines))
    out = ["# Agent 3 against the teachers' marks", "", "| Script | Teacher total | System total | Diff | Exam flags |",
           "|---|---|---|---|---|"]
    for sid, t, s, flags in totals_rows:
        out.append(f"| {sid} | {t} | {s:g} | {s - t:+g} | {', '.join(flags)} |")
    summary = summarise(all_records)
    out += ["", "## Per-question agreement", "", "```", json.dumps(summary, indent=1), "```", ""] + sections
    return "\n".join(out), {"summary": summary, "records": all_records, "totals": totals_rows}


# --------------------------------------------------------------------------- re-scoring saved grades

SCORING_FLAGS = {"unverified_quote", "alternative_credit", "unsourced_alternative", "diagram_credited",
                 "capped_by_structure"}


def rescore_script(script_id: str) -> dict[str, Any]:
    """Apply the current scoring rules to the model's saved verdicts (no model call).

    Questions regraded later (``evaluation_anyn.json``) replace the earlier results first. Writes
    ``evaluation_current.json``: the best evaluation we have for the script, used to test agent 4.
    """
    from pipeline.evaluation import scoring
    from pipeline.evaluation.rubric import Rubric

    folder = script_dir(script_id)
    saved = storage.load_json(folder / "items.json")
    items = items_from_saved(saved)
    answers = {i.qid: i.answer for i in items}
    rubrics = {r["qid"]: Rubric.from_dict(r) for r in load_rubrics(saved["exam_id"])["rubrics"]}
    evaluation = storage.load_json(folder / "evaluation.json")
    newer: dict[str, Any] = {}
    if (folder / "evaluation_anyn.json").exists():
        newer = {q["qid"]: q for q in storage.load_json(folder / "evaluation_anyn.json")["questions"]
                   if q["status"] == "graded"}  # a failed regrade must not replace a good grade
    questions = []
    for q in evaluation["questions"]:
        q = dict(newer.get(q["qid"], q))
        if q["status"] == "graded" and q["qid"] in rubrics and q.get("criteria"):
            grade, ids = scoring.grade_from_result(q)
            scored = scoring.score_question(rubrics[q["qid"]], answers[q["qid"]], grade, ids)
            q.update(awarded=scored["awarded"], criteria=scored["criteria"], extra_credit=scored["extra_credit"],
                     extra_marks=scored["extra_marks"], raw_marks=scored["raw_marks"],
                     flags=sorted((set(q["flags"]) - SCORING_FLAGS) | set(scored["flags"])))
        questions.append(q)
    totals = scoring.compute_totals(questions, items)
    counted = set(totals["counted_qids"])
    for q in questions:
        q["counted"] = q["qid"] in counted
    out = {**evaluation, "questions": questions, **totals, "prompt_version": grader.PROMPT_VERSION}
    storage.save_json(folder / "evaluation_current.json", out)
    return out


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["ocr", "match", "grade", "report", "rescore"])
    parser.add_argument("scripts", nargs="+")
    parser.add_argument("--model", default=app_module.DEFAULT_MODEL)
    parser.add_argument("--grader-model", default=grader.DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=app_module.DEFAULT_OLLAMA_URL)
    args = parser.parse_args()
    if args.action == "report":
        print(build_report(args.scripts)[0])
        return
    for script_id in args.scripts:
        if args.action == "rescore":
            ev = rescore_script(script_id)
            print(script_id, "total", ev["totals"]["overall"] if "totals" in ev else ev.get("overall"), flush=True)
        elif args.action == "ocr":
            ocr_script(script_id, args.model, args.ollama_url)
        elif args.action == "match":
            match_script(script_id, args.model, args.ollama_url)
        else:
            grade_script(script_id, args.grader_model, args.ollama_url)


if __name__ == "__main__":
    _cli()

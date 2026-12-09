"""Run agents 2 and 3 for one parsed script: rubrics -> retrieval -> grading -> scorecard.

Used by the web job (after OCR and mapping) and by the "re-run grading" endpoint (from the
saved mapping, no OCR). Progress goes out through a ``publish(event, **data)`` callback so
the same code serves server-sent events and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from pipeline import storage
from pipeline.evaluation import grader
from pipeline.evaluation import rubric as rubric_agent
from pipeline.evaluation.evaluate import evaluate_script
from pipeline.mapping_parser import QAItem

Publish = Callable[..., None]


def list_knowledge_bases(base: Path | None = None) -> list[dict[str, Any]]:
    from pipeline.retrieval import supabase_store

    if supabase_store.enabled():
        return supabase_store.list_knowledge_bases()

    root = (base or storage.DATA_DIR) / "kb"
    found = []
    if root.exists():
        for folder in sorted(root.iterdir()):
            manifest = folder / "manifest.json"
            if manifest.exists():
                try:
                    data = storage.load_json(manifest)
                except (OSError, ValueError):
                    continue
                found.append({
                    "kb_id": folder.name,
                    "chunks": data.get("chunks", 0),
                    "created": data.get("created", ""),
                    "books": [{"book_id": b.get("book_id"), "cite": b.get("cite"), "title": b.get("title"),
                               "chunks": b.get("chunks")} for b in data.get("books", [])],
                })
    return found


def load_kb(kb_id: str, ollama_url: str, publish: Publish) -> Any | None:
    if not kb_id:
        return None
    try:
        from pipeline.retrieval.search import KnowledgeBase

        return KnowledgeBase(kb_id, ollama_url=ollama_url)
    except (OSError, KeyError, ValueError):
        publish("status", message=f"Knowledge base '{kb_id}' not found; grading without textbook evidence.")
        return None


def parse_boundaries(text: str) -> tuple[float, ...]:
    out = []
    for part in (text or "").replace(";", ",").split(","):
        try:
            out.append(float(part))
        except ValueError:
            continue
    return tuple(out)


def run_evaluation(
    *,
    job_id: str,
    exam_id: str,
    items: list[QAItem],
    key_text: str,
    kb_id: str,
    grader_model: str,
    ollama_url: str,
    publish: Publish,
    boundary_marks: tuple[float, ...] = (),
    rebuild_rubrics: bool = False,
) -> dict[str, Any] | None:
    """Build or load the rubrics, grade every answer, save and publish the scorecard."""
    kb = load_kb(kb_id, ollama_url, publish)

    existing = rubric_agent.load_rubrics(exam_id)
    if key_text.strip():
        publish("status", message="Building rubrics from the marking scheme…")
        payload = rubric_agent.build_rubrics(
            exam_id, items, key_text, kb=kb,
            llm_call=rubric_agent.default_llm_call(grader_model, ollama_url),
            model=grader_model, kb_id=kb_id if kb else "", force=rebuild_rubrics,
            progress=lambda r, position, total: publish(
                "rubric_ready", rubric=r.to_dict(), index=position, total=total),
        )
    elif existing:
        payload = existing
        publish("rubrics_loaded", exam_id=exam_id, count=len(existing.get("rubrics", [])))
    else:
        publish("status", message="No marking scheme for this exam: upload a key to enable grading.")
        return None

    answered = sum(1 for i in items if i.answer.strip())
    publish("status", message=f"Grading {answered} answered question(s)…")
    folder = storage.job_dir(job_id)

    def checkpoint(partial: list[dict[str, Any]]) -> None:
        try:
            storage.save_json(folder / "evaluation.partial.json", {"questions": partial})
        except OSError:
            pass

    evaluation = evaluate_script(
        items, payload, kb=kb,
        llm_call=grader.default_llm_call(grader_model, ollama_url),
        model=grader_model, job_id=job_id, exam_id=exam_id, boundary_marks=boundary_marks,
        progress=lambda r, position, total: publish("question_graded", result=r, index=position, total=total),
        checkpoint=checkpoint,
    )
    evaluation["kb_id"] = kb_id if kb else ""
    storage.save_json(folder / "evaluation.json", evaluation)
    try:
        (folder / "evaluation.partial.json").unlink()
    except OSError:
        pass
    publish("scorecard", evaluation=evaluation)
    return evaluation

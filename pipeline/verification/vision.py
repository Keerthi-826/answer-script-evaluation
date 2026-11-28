"""Agent 4, step 3: look at the page image to see whether a diagram is actually drawn.

The grader only reads OCR text, so a drawn diagram is invisible to it. Here a vision model is shown
the answer's pages one at a time and asked for facts: is a diagram drawn on this page, and which of the diagram parts
that the rubric asks for can be seen. It is never asked for a mark; code maps the checklist onto the rubric.

Model choice (measured in Phase 6.3 on seven real pages, three of them with a drawing): Qwen3-VL 4B got 7 of 7 right.
Gemma 3 4B got 3 of 7: it called plain handwritten text, a caption and the page watermark "diagrams". Gemma stays
the text re-grader; the vision check uses Qwen3-VL.

A diagram is often drawn on the page after the text that introduces it (a caption at the bottom of one page,
the drawing on the next), so the page after the answer's last page is sent too.

CLI for the real scripts: python -m pipeline.verification.vision S42 S06 S32 S43
"""

from __future__ import annotations

import argparse
import base64
import io
import re
from pathlib import Path
from typing import Any, Callable

from pipeline import llm, storage
from pipeline.evaluation.rubric import Criterion, Rubric
from pipeline.evaluation import scoring
from pipeline.evaluation.scoring import is_diagram_criterion

DEFAULT_MODEL = "qwen3-vl:4b-instruct"
IMAGE_SIDE = 1100          # longest side in pixels; Gemma 3 reads images at about 900 px
MAX_NEW_TOKENS = 300
NUM_CTX = 4096
VisionCall = Callable[[str, dict[str, Any], list[str]], dict[str, Any]]

PAGE_SCHEMA = {
    "type": "object",
    "properties": {"has_drawn_diagram": {"type": "boolean"}, "what_is_drawn": {"type": "string"}},
    "required": ["has_drawn_diagram", "what_is_drawn"],
}
PARTS_SCHEMA = {
    "type": "object",
    "properties": {
        "parts": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "visible": {"type": "boolean"}},
            "required": ["id", "visible"]}},
        "note": {"type": "string"},
    },
    "required": ["parts", "note"],
}


def diagram_criteria(rubric: Rubric | None) -> list[Criterion]:
    return [c for c in (rubric.criteria if rubric else []) if is_diagram_criterion(c)]


def pages_to_show(answer_pages: list[int], total_pages: int) -> list[int]:
    """The answer's pages plus the next one (where a diagram introduced at the foot of a page is drawn)."""
    if not answer_pages:
        return []
    last = max(answer_pages)
    return sorted({*answer_pages, *([last + 1] if last < total_pages else [])})


def render_pages(pdf_path: Path, numbers: list[int], side: int = IMAGE_SIDE) -> list[str]:
    import fitz
    from PIL import Image

    out: list[str] = []
    with fitz.open(pdf_path) as pdf:
        for n in numbers:
            pix = pdf[n - 1].get_pixmap(matrix=fitz.Matrix(1.0, 1.0), alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            image.thumbnail((side, side), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            out.append(base64.b64encode(buffer.getvalue()).decode())
    return out


PAGE_PROMPT = """Look at this page of a student's handwritten exam answer. Is there a hand-drawn diagram on the page
(for example boxes, ovals, stick figures with lines or arrows between them)? Pages that contain only handwritten
sentences, lists or a heading are NOT diagrams. Answer has_drawn_diagram true or false, and describe in one sentence
what is drawn (or say 'only written text')."""


# What each kind of diagram criterion looks like on the page. The model is asked only whether such a thing is drawn,
# never whether it matches the key's wording (the key lists examples; the teacher decides if the content is right).
PART_KINDS = (
    (r"boundar", "a system boundary (a large box or dashed outline enclosing the use cases)"),
    (r"actors?", "actors (stick figures or labelled people/systems outside the use cases)"),
    (r"use cases?", "use cases (ovals or ellipses with a label inside)"),
    (r"attributes|methods", "attributes or methods listed inside the class boxes"),
    (r"classes", "classes (boxes with a name at the top)"),
    (r"entities|objects|components|nodes|lifelines|symbols?", "the main shapes the question asks for"),
)


def part_kind(c: Criterion) -> str:
    for pattern, description in PART_KINDS:
        if re.search(pattern, c.point, re.I):
            return description
    return "the main parts the question asks for"


def parts_prompt(question: str, criteria: list[Criterion]) -> str:
    parts = "\n".join(f"- {c.id}: {part_kind(c)}" for c in criteria)
    return f"""These pages show a student's hand-drawn diagram for this exam question:
{question}

For each item below, "visible" is true if that kind of thing is drawn in the diagram. Do not judge whether the
labels are the right ones; only say whether the thing is drawn.
{parts}
"note": one short sentence on what you can see. Return JSON only."""


def default_vision_call(model: str, ollama_url: str) -> VisionCall:
    def call(prompt: str, schema: dict[str, Any], images: list[str]) -> dict[str, Any]:
        return llm.generate_json(prompt, schema, model, ollama_url, MAX_NEW_TOKENS, images=images, num_ctx=NUM_CTX)

    return call


def check_diagram(question: str, rubric: Rubric | None, images: list[str], call: VisionCall) -> dict[str, Any]:
    """The vision checklist for one question, in the shape ``reconcile.vision_mismatch`` expects.

    One call per page decides whether anything is drawn there (a page is judged on its own, which is what the
    model does reliably); one more call on the pages with a drawing lists which rubric parts can be seen.
    """
    criteria = diagram_criteria(rubric)
    if not criteria or not images:
        return {"checked": False, "reason": "no diagram criteria" if not criteria else "no page images"}
    drawn_pages: list[int] = []
    notes: list[str] = []
    for position, image in enumerate(images):
        page = call(PAGE_PROMPT, PAGE_SCHEMA, [image])
        if bool(page.get("has_drawn_diagram")):
            drawn_pages.append(position)
            notes.append(str(page.get("what_is_drawn", ""))[:160])
    if not drawn_pages:
        return {"checked": True, "drawn": False, "parts": {c.id: False for c in criteria}, "pages_shown": len(images),
                "drawn_page_positions": [], "note": "only written text"}
    raw = call(parts_prompt(question, criteria), PARTS_SCHEMA, [images[i] for i in drawn_pages])
    seen = {str(p.get("id")): bool(p.get("visible")) for p in raw.get("parts", []) if isinstance(p, dict)}
    return {"checked": True, "drawn": True, "parts": {c.id: seen.get(c.id, False) for c in criteria},
            "pages_shown": len(images), "drawn_page_positions": drawn_pages, "note": " ".join(notes)[:300]}


def with_mark(question: dict[str, Any], rubric: Rubric, answer: str, check: dict[str, Any]) -> dict[str, Any]:
    """Add ``awarded``: what the question scores when the page image, not the text guess, decides diagram credit."""
    if not check.get("checked"):
        return check
    grade, ids = scoring.grade_from_result(question)
    return {**check, "awarded": scoring.score_question(rubric, answer, grade, ids, diagram=check)["awarded"]}


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Page-image diagram check on the real scripts.")
    parser.add_argument("scripts", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    import app as app_module
    from pipeline import realdata
    from pipeline.evaluation.evaluate import items_from_saved
    from pipeline.evaluation.rubric import load_rubrics
    from pipeline.verification.pages import pages_for_answer

    call = default_vision_call(args.model, app_module.DEFAULT_OLLAMA_URL)
    for sid in args.scripts:
        folder = realdata.script_dir(sid)
        saved = storage.load_json(folder / "items.json")
        pages = storage.load_json(folder / "ocr.json")["pages"]
        rubrics = {r["qid"]: Rubric.from_dict(r) for r in load_rubrics(saved["exam_id"])["rubrics"]}
        results: dict[str, Any] = {}
        for item in items_from_saved(saved):
            rubric = rubrics.get(item.qid)
            if not item.answer.strip() or not diagram_criteria(rubric):
                continue
            shown = pages_to_show(pages_for_answer(item.answer, pages), len(pages))
            images = render_pages(realdata.find_pdf(sid), shown)
            result = check_diagram(item.question, rubric, images, call)
            result["pages"] = shown
            results[item.qid] = result
            print(sid, item.qid, "pages", shown, result, flush=True)
        storage.save_json(folder / "verify_vision.json", {"model": args.model, "results": results})


if __name__ == "__main__":
    _cli()

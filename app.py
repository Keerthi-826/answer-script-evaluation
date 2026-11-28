from __future__ import annotations

import base64
import io
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from PIL import Image

from pydantic import BaseModel

from pipeline import export, llm, orchestrate, storage
from pipeline.evaluation import rubric as rubric_agent
from pipeline.evaluation.evaluate import items_from_saved
from pipeline.evaluation.key_parser import read_key_text
from pipeline.mapping_parser import QAItem, exam_summary, parse_mapping, parse_question_paper
from pipeline.verification import regrade as verifier_agent
from pipeline.verification import reconcile, verify as verification_store
from pipeline.verification.run import run_verification


# Same model as the notebook (Qwen/Qwen3-VL-4B-Instruct), served by Ollama.
DEFAULT_MODEL = os.getenv("QWEN_MODEL", "qwen3-vl:4b-instruct")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PDF_RENDER_SCALE = 1.3
OCR_MAX_NEW_TOKENS = 3072
MATCH_MAX_NEW_TOKENS = 16384
MATCH_CONTEXT_TOKENS = int(os.getenv("QWEN_NUM_CTX", "65536"))
PROMPT = """
Transcribe all handwritten and printed question/answer text visible in this page.

Rules:
- Return ONLY the transcription.
- Preserve the original wording; do not summarize or rewrite.
- Do not correct spelling or grammar.
- Preserve paragraphs, line breaks, headings, question numbers and subquestion labels.
- Preserve mathematical expressions, equations, symbols, lists and examples as accurately as possible.
- Question labels at the start of an answer are a number followed by an optional
  letter, such as "4 a)", "4(a)", "2 b)", "5)". The handwritten letter "a" is often
  mistaken for the digit "0" (and "b" for "6", "l" for "1"). A label like "40)" is
  almost certainly "4 a)". Read each label as number + letter when a letter fits the
  surrounding sequence (4 a), 4 b), 4 c)...), and write it as "4 a)".
- Do not invent missing text.
- If a word or short section cannot be read, write [UNCLEAR].
- Include crossed-out text only if it is still clearly intended as content.
- Ignore page borders and unrelated marks.
- Completely ignore institutional watermarks, college names, logos, and boilerplate
  text that is pre-printed on the answer booklet pages. In particular, omit any
  occurrence of: "VIGNANA JYOTHI", "TAMASOMA JYOTIRGAMAYA", "JYOTHI",
  "START FROM HERE", "WRITE ON BOTH SIDES OF EACH SHEET", and similar
  header/footer/watermark text that is not part of the student's handwriting or
  the question paper content.
"""


def matching_prompt(question_text: str, answer_text: str) -> str:
    return f"""
Process every question and numbered subquestion in the exact order and with the
exact numbering shown in the QUESTION PAPER. For each one, copy the complete
question text, then immediately give its complete corresponding answer. Never
reorder or renumber items based on the answer booklet.

Match answers primarily by the student's question/subquestion number; use answer
content and context only to resolve missing or inconsistent numbering. Copy
answers faithfully from the answer booklet, including continuations across pages.
Do not invent or summarize answers. If no answer can be identified, write exactly:
ANSWER NOT FOUND.

Answers must be copied IN FULL, word for word, from the first line of the student's
answer to its last line: every paragraph, bullet, step, equation, example and
diagram label. Never shorten, abbreviate, paraphrase, or replace text with "..."
or "etc.". Do not stop partway through an answer. An answer ends only where the
student starts the answer to a different question. Each part of the booklet belongs
to exactly one question; never repeat the same text under two questions.

OCR LABEL ERRORS: the answer booklet was read by handwriting recognition, so the
student's labels are often garbled. Letters get read as digits or vice versa: "4 a)"
may appear as "40)", "4o)", "4 0", "4)" or "u a)"; "b" as "6"; "l" as "1"; "S" as "5".
Never conclude "ANSWER NOT FOUND" just because the exact label is missing. Before
doing so, look for a garbled variant of the label, and use the sequence: answers
appear in order, so the text between the answer for the previous question and the
answer for the next question (e.g. between "3 b)" and "4 b)") belongs to the
question in between (4 a)). Only write ANSWER NOT FOUND if the booklet truly has
no text for that question.

WHERE AN ANSWER STARTS: an answer begins at the FIRST line the student wrote for
that question, which is the line holding the question label (for example "Q2 a)",
"2(b)", "Ans:", "(4)") or, if there is no label, the first line after the previous
answer ends. Include that opening line and any heading, label, mark count, or
introductory sentence before the main content. Never begin an answer in the middle
of a paragraph or skip its opening lines. Text at the top of a new page that
continues the previous answer belongs to the previous answer; text at the top of a
page that starts a new question belongs to that new question from its first word.
Before writing each answer, locate its first line in the answer booklet and start
copying from exactly that line.

QUESTION NUMBERS: the heading must use the label printed in the QUESTION PAPER,
character for character. If Part A is labelled a, b, c, d, e, the headings are
"## Question a", "## Question b", and so on, NOT 1a, 1b, 1c. Part B labels such as
1a, 1b, 2... are used only for the Part B questions that carry them. Do not
convert, add, or drop digits or letters. The student may have written different
numbers (e.g. 1a for the first Part A question); that affects only where you find
the answer, never the heading.

Part A has five separate questions; include all five. In Part B, output every
printed question separately in paper order; treat "OR" options as separate
questions and do not combine them.

QUESTION PAPER:
<QUESTION_PAPER>
{question_text}
</QUESTION_PAPER>

ANSWER BOOKLET:
<ANSWER_BOOKLET>
{answer_text}
</ANSWER_BOOKLET>

Use this format for every item:
## Question [exact question-paper number]
[Complete question text exactly as printed]
**Answer:** [complete answer or ANSWER NOT FOUND]

Return only these question-and-answer entries.
"""


@dataclass
class Job:
    events: list[dict[str, Any]] = field(default_factory=list)
    condition: threading.Condition = field(default_factory=threading.Condition)
    done: bool = False

    def publish(self, event: str, **data: Any) -> None:
        with self.condition:
            self.events.append({"event": event, "data": data})
            self.condition.notify_all()


jobs: dict[str, Job] = {}
app = FastAPI(title="Qwen HTR API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def image_as_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def generate(
    prompt: str,
    model: str,
    ollama_url: str,
    max_new_tokens: int,
    image: Image.Image | None = None,
    num_ctx: int | None = None,
) -> str:
    # Streams from Ollama (no single 30-minute cap) and stops repetition loops.
    try:
        return llm.generate_text(
            prompt,
            model,
            ollama_url,
            max_new_tokens,
            image_b64=image_as_base64(image) if image is not None else None,
            num_ctx=num_ctx,
        ).text
    except llm.LLMError as exc:
        raise RuntimeError(str(exc)) from exc


def transcribe_page(image: Image.Image, model: str, ollama_url: str) -> str:
    result = generate(PROMPT, model, ollama_url, OCR_MAX_NEW_TOKENS, image=image)
    if not result:
        raise RuntimeError("Qwen returned an empty transcription.")
    return result


def match_questions_and_answers(
    question_text: str, answer_text: str, model: str, ollama_url: str
) -> str:
    result = generate(
        matching_prompt(question_text, answer_text),
        model,
        ollama_url,
        MATCH_MAX_NEW_TOKENS,
        num_ctx=MATCH_CONTEXT_TOKENS,
    )
    if not result:
        raise RuntimeError("Qwen returned an empty matching result.")
    return result


def combine_pages(page_texts: list[str], label: str) -> str:
    return "\n\n".join(
        f"--- {label} PAGE {i} ---\n{text}"
        for i, text in enumerate(page_texts, start=1)
    )


def check_ollama(ollama_url: str) -> None:
    try:
        response = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Start Ollama and make sure it is listening "
            f"at {ollama_url}."
        ) from exc


def ocr_pdf(
    job: Job,
    pdf_bytes: bytes,
    document: str,
    model: str,
    ollama_url: str,
    max_width: int,
    max_height: int,
) -> list[str]:
    texts = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        page_count = len(pdf)
        if not page_count:
            raise RuntimeError(f"The {document} PDF has no pages.")
        job.publish("page_count", document=document, total=page_count)
        for index, source_page in enumerate(pdf):
            number = index + 1
            job.publish(
                "page_started", document=document, page=number, total=page_count
            )
            pixmap = source_page.get_pixmap(
                matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE),
                alpha=False,
            )
            image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
            image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            try:
                transcription = transcribe_page(image, model, ollama_url)
            except (RuntimeError, requests.RequestException):
                transcription = "[OCR FAILED]"
            texts.append(transcription)
            job.publish(
                "page_result",
                document=document,
                page=number,
                total=page_count,
                image=f"data:image/png;base64,{image_as_base64(image)}",
                transcription=transcription,
            )
    return texts


def save_stage(job_id: str | None, name: str, content: Any) -> None:
    """Persist a stage output under data/jobs/<job_id>/. Never fails the job."""
    if not job_id:
        return
    try:
        path = storage.job_dir(job_id) / name
        if isinstance(content, str):
            storage.save_text(path, content)
        else:
            storage.save_json(path, content)
    except (OSError, ValueError, TypeError):
        pass


def parse_and_save_items(
    job: Job, job_id: str | None, matched: str, question_text: str
) -> tuple[list[QAItem], str] | None:
    """Turn the Markdown into structured items for agents 2 and 3 (best effort)."""
    try:
        result = parse_mapping(matched, question_text)
        parsed = result.to_dict()
    except Exception as exc:  # parsing must never break the existing flow
        job.publish("status", message=f"Could not structure the answers: {exc}")
        return None
    questions = [
        {k: q[k] for k in ("qid", "part", "number", "question", "max_marks", "main", "or_group")}
        for q in parsed["items"]
    ]
    # Re-uploading the same paper can OCR slightly differently; reuse its saved exam so
    # the rubrics built for it are found again.
    exam_id = storage.find_matching_exam(questions) or storage.exam_id_for(question_text)
    parsed["exam_id"] = exam_id
    save_stage(job_id, "items.json", parsed)
    if job_id:
        try:
            path = storage.exam_dir(exam_id) / "questions.json"
            if not path.exists():
                storage.save_json(
                    path, {"exam_id": exam_id, "questions": questions, "summary": parsed["summary"]}
                )
        except (OSError, ValueError):
            pass
    job.publish("items_parsed", **parsed)
    return result.items, exam_id


def answer_pdf_path(job_id: str | None) -> Path | None:
    return storage.job_dir(job_id) / "answer.pdf" if job_id else None


def save_answer_pdf(job_id: str | None, data: bytes) -> None:
    """Keep the uploaded answer booklet so the page images can be checked later. Never fails the job."""
    path = answer_pdf_path(job_id)
    if path is None:
        return
    try:
        path.write_bytes(data)
    except OSError:
        pass


def process_job(
    job: Job,
    question_pdf: bytes,
    answer_pdf: bytes,
    model: str,
    ollama_url: str,
    max_width: int,
    max_height: int,
    job_id: str | None = None,
    grading: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
) -> None:
    try:
        job.publish("status", message="Checking Ollama connection…")
        check_ollama(ollama_url)
        save_answer_pdf(job_id, answer_pdf)  # agent 4 looks at the page images later

        question_ocr = ocr_pdf(
            job, question_pdf, "question", model, ollama_url, max_width, max_height
        )
        answer_ocr = ocr_pdf(
            job, answer_pdf, "answer", model, ollama_url, max_width, max_height
        )
        question_text = combine_pages(question_ocr, "QUESTION PAPER")
        answer_text = combine_pages(answer_ocr, "ANSWER BOOKLET")
        save_stage(
            job_id,
            "ocr.json",
            {"model": model, "question_pages": question_ocr, "answer_pages": answer_ocr},
        )

        job.publish("status", message="Matching questions to answers…")
        matched = match_questions_and_answers(
            question_text, answer_text, model, ollama_url
        )
        save_stage(job_id, "mapping.md", matched)
        job.publish(
            "matched",
            markdown=matched,
            question_text=question_text,
            answer_text=answer_text,
        )
        parsed = parse_and_save_items(job, job_id, matched, question_text)
        graded = False
        if parsed and grading and job_id:
            items, exam_id = parsed
            try:
                evaluation = orchestrate.run_evaluation(
                    job_id=job_id, exam_id=exam_id, items=items, publish=job.publish, **grading
                )
                graded = evaluation is not None
            except Exception as exc:  # the mapping is already saved; report the grading failure
                job.publish("job_error", message=f"Grading failed: {exc}")
                return
            if graded and verification:
                # The scorecard is already published; verification adds to it and must never fail the job.
                try:
                    run_verification(
                        job_id=job_id, evaluation=evaluation, items=items,
                        rubrics_payload=rubric_agent.load_rubrics(exam_id), answer_pages=answer_ocr,
                        answer_pdf=answer_pdf_path(job_id), ollama_url=ollama_url, vision_model=model,
                        kb=orchestrate.load_kb(grading["kb_id"], ollama_url, job.publish),
                        publish=job.publish, **verification,
                    )
                except Exception as exc:
                    job.publish("status", message=f"Verification skipped: {exc}")
        job.publish("complete", message="Evaluation complete." if graded else "Matching complete.")
    except (RuntimeError, requests.RequestException, fitz.FileDataError) as exc:
        job.publish("job_error", message=str(exc))
    finally:
        with job.condition:
            job.done = True
            job.condition.notify_all()


DEFAULT_KB = os.getenv("KB_ID", "se-sommerville9-ghezzi2")


def resolve_kb(kb_id: str | None) -> str:
    """The knowledge base to use: the one asked for, else the default if it has been built."""
    if kb_id is not None:
        return kb_id
    built = (storage.DATA_DIR / "kb" / DEFAULT_KB / "manifest.json").exists()
    return DEFAULT_KB if built else ""


@app.post("/api/jobs")
async def create_job(
    question_file: UploadFile = File(...),
    answer_file: UploadFile = File(...),
    key_file: UploadFile | None = File(None),
    model: str = Form(DEFAULT_MODEL),
    ollama_url: str = Form(DEFAULT_OLLAMA_URL),
    max_width: int = Form(1400),
    max_height: int = Form(1800),
    grade: bool = Form(True),
    kb_id: str | None = Form(None),
    grader_model: str = Form(rubric_agent.DEFAULT_MODEL),
    boundary_marks: str = Form(""),
    rebuild_rubrics: bool = Form(False),
    verify: bool = Form(True),
    verifier_model: str = Form(verifier_agent.DEFAULT_MODEL),
    verify_policy: str = Form("flag_only"),
) -> dict[str, str]:
    if verify_policy not in reconcile.POLICIES:
        raise HTTPException(status_code=400, detail=f"verify_policy must be one of {', '.join(reconcile.POLICIES)}.")
    pdfs = []
    for upload, label in (
        (question_file, "question paper"),
        (answer_file, "answer booklet"),
    ):
        if upload.content_type != "application/pdf":
            raise HTTPException(
                status_code=400, detail=f"The {label} must be a PDF file."
            )
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"The {label} PDF is empty.")
        pdfs.append(data)

    key_text = ""
    if key_file is not None and key_file.filename:
        key_bytes = await key_file.read()
        if key_bytes:
            key_text = read_key_text(key_bytes, key_file.filename)
            if not key_text.strip():
                raise HTTPException(status_code=400, detail="The marking scheme has no readable text.")

    # Grading needs a marking scheme: the uploaded key, or rubrics saved for this exam.
    grading = (
        dict(
            key_text=key_text,
            kb_id=resolve_kb(kb_id),
            grader_model=grader_model,
            ollama_url=ollama_url,
            boundary_marks=orchestrate.parse_boundaries(boundary_marks),
            rebuild_rubrics=rebuild_rubrics,
        )
        if grade
        else None
    )
    job_id = str(uuid.uuid4())
    job = Job()
    jobs[job_id] = job
    threading.Thread(
        target=process_job,
        args=(job, *pdfs, model, ollama_url, max_width, max_height, job_id, grading,
              dict(verifier_model=verifier_model, policy=verify_policy) if (grade and verify) else None),
        daemon=True,
    ).start()
    return {"job_id": job_id}


def evaluate_job(job: Job, job_id: str, grading: dict[str, Any]) -> None:
    """Re-run agents 2 and 3 on a saved mapping (no OCR)."""
    try:
        job.publish("status", message="Checking Ollama connection…")
        check_ollama(grading["ollama_url"])
        repair_saved_items(storage.DATA_DIR / "jobs" / job_id)
        saved = storage.load_json(storage.DATA_DIR / "jobs" / job_id / "items.json")
        items = items_from_saved(saved)
        exam_id = saved.get("exam_id", "")
        if not exam_id:
            raise RuntimeError("This job has no saved exam; run it again with its question paper.")
        job.publish("items_parsed", **saved)
        done = orchestrate.run_evaluation(
            job_id=job_id, exam_id=exam_id, items=items, publish=job.publish, **grading
        )
        job.publish("complete", message="Evaluation complete." if done else "Nothing to grade.")
    except Exception as exc:
        job.publish("job_error", message=str(exc))
    finally:
        with job.condition:
            job.done = True
            job.condition.notify_all()


def repair_saved_items(folder: Path) -> None:
    """Fix a job saved before the marks column ("4M CO1 BL2") was readable.

    Re-reads the saved question-paper OCR and fills in marks, cleaned question text and the
    summary in ``items.json``. Idempotent; the grader's results are never touched here.
    """
    items_path, ocr_path = folder / "items.json", folder / "ocr.json"
    if not items_path.exists() or not ocr_path.exists():
        return
    try:
        saved = storage.load_json(items_path)
        pages = storage.load_json(ocr_path).get("question_pages") or []
        fresh = {i.qid: i for i in parse_question_paper("\n".join(pages))}
    except Exception:
        return
    changed = False
    for entry in saved.get("items", []):
        new = fresh.get(entry["qid"])
        if new is None:
            continue
        if new.max_marks is not None and entry.get("max_marks") != new.max_marks:
            entry["max_marks"], changed = new.max_marks, True
        if new.question and entry.get("question") != new.question:
            entry["question"], changed = new.question, True
    if changed:
        saved["summary"] = exam_summary(items_from_saved(saved))
        items_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")


def _saved_job_dir(job_id: str) -> Path:
    try:
        folder = storage.DATA_DIR / "jobs" / storage._safe(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job id.")
    repair_saved_items(folder)
    return folder


@app.post("/api/jobs/{job_id}/evaluate")
async def reevaluate_job(
    job_id: str,
    key_file: UploadFile | None = File(None),
    ollama_url: str = Form(DEFAULT_OLLAMA_URL),
    kb_id: str | None = Form(None),
    grader_model: str = Form(rubric_agent.DEFAULT_MODEL),
    boundary_marks: str = Form(""),
    rebuild_rubrics: bool = Form(False),
) -> dict[str, str]:
    folder = _saved_job_dir(job_id)
    if not (folder / "items.json").exists():
        raise HTTPException(status_code=404, detail="No saved mapping for this job.")
    key_text = ""
    if key_file is not None and key_file.filename:
        data = await key_file.read()
        if data:
            key_text = read_key_text(data, key_file.filename)
    grading = dict(
        key_text=key_text,
        kb_id=resolve_kb(kb_id),
        grader_model=grader_model,
        ollama_url=ollama_url,
        boundary_marks=orchestrate.parse_boundaries(boundary_marks),
        rebuild_rubrics=rebuild_rubrics,
    )
    new_id = str(uuid.uuid4())
    job = Job()
    jobs[new_id] = job
    threading.Thread(target=evaluate_job, args=(job, job_id, grading), daemon=True).start()
    return {"job_id": new_id, "source_job": job_id}


def _load_verification(folder: Path) -> dict[str, Any] | None:
    path = folder / "verification.json"
    return storage.load_json(path) if path.exists() else None


def _effective(folder: Path, evaluation: dict[str, Any]) -> dict[str, Any]:
    """The grader's evaluation with the verifier's policy marks and the teacher's decisions applied."""
    verification = _load_verification(folder)
    decisions = verification_store.load_decisions(folder)
    if verification is None and not decisions:
        return evaluation
    items = items_from_saved(storage.load_json(folder / "items.json"))
    return verification_store.effective_evaluation(evaluation, verification, decisions, items)


def _with_current_marks(folder: Path, evaluation: dict[str, Any]) -> dict[str, Any]:
    """Show each question's maximum from the (repaired) items, and the script's maximum total."""
    try:
        saved = storage.load_json(folder / "items.json")
    except Exception:
        return evaluation
    by_qid = {i["qid"]: i for i in saved.get("items", [])}
    evaluation = dict(evaluation, questions=[
        dict(q, max_marks=by_qid.get(q["qid"], q).get("max_marks", q.get("max_marks")),
             question=by_qid.get(q["qid"], q).get("question", q.get("question")))
        for q in evaluation["questions"]
    ])
    evaluation["totals"] = dict(evaluation.get("totals", {}), max=saved.get("summary", {}).get("countable_total", 0.0))
    return evaluation


@app.get("/api/jobs/{job_id}/evaluation")
def get_evaluation(job_id: str, format: str = "json", effective: bool = True):
    folder = _saved_job_dir(job_id)
    path = folder / "evaluation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="This job has not been graded yet.")
    evaluation = storage.load_json(path)  # the grader's own result; never edited
    shown = _with_current_marks(folder, _effective(folder, evaluation) if effective else evaluation)
    if format == "csv":
        verification = _load_verification(folder) if effective else None
        return PlainTextResponse(
            export.evaluation_to_csv(shown, verification, verification_store.load_decisions(folder)),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="evaluation-{job_id[:8]}.csv"'},
        )
    if format != "json":
        raise HTTPException(status_code=400, detail="format must be json or csv.")
    return shown


@app.get("/api/jobs/{job_id}/pages/{number}")
def get_answer_page(job_id: str, number: int) -> Response:
    """One page of the saved answer booklet as an image (1-based), for the review screen."""
    path = _saved_job_dir(job_id) / "answer.pdf"
    if not path.exists():
        raise HTTPException(status_code=404, detail="The answer booklet was not saved for this job.")
    try:
        with fitz.open(path) as pdf:
            if not 1 <= number <= len(pdf):
                raise HTTPException(status_code=404, detail=f"The booklet has {len(pdf)} pages.")
            pixmap = pdf[number - 1].get_pixmap(matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE), alpha=False)
            return Response(pixmap.tobytes("png"), media_type="image/png", headers={"Cache-Control": "max-age=3600"})
    except fitz.FileDataError:
        raise HTTPException(status_code=404, detail="The saved answer booklet could not be opened.")


class Decision(BaseModel):
    awarded: float
    reason: str = ""


@app.get("/api/jobs/{job_id}/verification")
def get_verification(job_id: str) -> dict[str, Any]:
    folder = _saved_job_dir(job_id)
    verification = _load_verification(folder)
    if verification is None:
        raise HTTPException(status_code=404, detail="This job has not been verified yet.")
    return {**verification, "decisions": verification_store.load_decisions(folder)}


@app.put("/api/jobs/{job_id}/decisions/{qid}")
def put_decision(job_id: str, qid: str, decision: Decision) -> dict[str, Any]:
    """A teacher's mark for one question. It overrides the grader and the verifier; the originals are kept."""
    folder = _saved_job_dir(job_id)
    path = folder / "evaluation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="This job has not been graded yet.")
    evaluation = storage.load_json(path)
    question = next((q for q in evaluation["questions"] if q["qid"] == qid), None)
    if question is None:
        raise HTTPException(status_code=404, detail=f"No question {qid} in this job.")
    try:
        verification_store.save_decision(folder, qid, decision.awarded, float(question["max_marks"]), decision.reason)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _effective(folder, evaluation)


@app.delete("/api/jobs/{job_id}/decisions/{qid}")
def delete_decision(job_id: str, qid: str) -> dict[str, Any]:
    folder = _saved_job_dir(job_id)
    if not (folder / "evaluation.json").exists():
        raise HTTPException(status_code=404, detail="This job has not been graded yet.")
    verification_store.remove_decision(folder, qid)
    return _effective(folder, storage.load_json(folder / "evaluation.json"))


def verify_saved_job(job: Job, job_id: str, settings: dict[str, Any], ollama_url: str, kb_id: str) -> None:
    """Run agent 4 again on a saved, graded job (no OCR, no grading)."""
    try:
        job.publish("status", message="Checking Ollama connection…")
        check_ollama(ollama_url)
        folder = storage.DATA_DIR / "jobs" / job_id
        repair_saved_items(folder)
        saved = storage.load_json(folder / "items.json")
        evaluation = storage.load_json(folder / "evaluation.json")
        ocr = storage.load_json(folder / "ocr.json") if (folder / "ocr.json").exists() else {}
        run_verification(
            job_id=job_id, evaluation=evaluation, items=items_from_saved(saved),
            rubrics_payload=rubric_agent.load_rubrics(saved["exam_id"]),
            answer_pages=ocr.get("answer_pages", []), answer_pdf=answer_pdf_path(job_id),
            ollama_url=ollama_url, vision_model=settings.get("vision_model", DEFAULT_MODEL),
            kb=orchestrate.load_kb(kb_id, ollama_url, job.publish), publish=job.publish,
            verifier_model=settings["verifier_model"], policy=settings["policy"],
        )
        job.publish("complete", message="Verification complete.")
    except Exception as exc:
        job.publish("job_error", message=str(exc))
    finally:
        with job.condition:
            job.done = True
            job.condition.notify_all()


@app.post("/api/jobs/{job_id}/verify")
async def reverify_job(
    job_id: str,
    ollama_url: str = Form(DEFAULT_OLLAMA_URL),
    kb_id: str | None = Form(None),
    verifier_model: str = Form(verifier_agent.DEFAULT_MODEL),
    vision_model: str = Form(DEFAULT_MODEL),
    verify_policy: str = Form("flag_only"),
) -> dict[str, str]:
    folder = _saved_job_dir(job_id)
    if not (folder / "evaluation.json").exists() or not (folder / "items.json").exists():
        raise HTTPException(status_code=404, detail="This job has not been graded yet.")
    if verify_policy not in reconcile.POLICIES:
        raise HTTPException(status_code=400, detail=f"verify_policy must be one of {', '.join(reconcile.POLICIES)}.")
    new_id = str(uuid.uuid4())
    job = Job()
    jobs[new_id] = job
    settings = dict(verifier_model=verifier_model, vision_model=vision_model, policy=verify_policy)
    threading.Thread(
        target=verify_saved_job, args=(job, job_id, settings, ollama_url, resolve_kb(kb_id)), daemon=True
    ).start()
    return {"job_id": new_id, "source_job": job_id}


@app.get("/api/jobs")
def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    root = storage.DATA_DIR / "jobs"
    if not root.exists():
        return []
    rows = []
    for folder in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[: max(1, min(limit, 200))]:
        row: dict[str, Any] = {
            "job_id": folder.name,
            "modified": int(folder.stat().st_mtime),
            "has_items": (folder / "items.json").exists(),
            "has_evaluation": (folder / "evaluation.json").exists(),
            "has_verification": (folder / "verification.json").exists(),
        }
        if row["has_evaluation"]:
            try:
                ev = storage.load_json(folder / "evaluation.json")
                row["totals"] = _effective(folder, ev).get("totals")
                if row["has_verification"]:
                    row["review_queue"] = len(storage.load_json(folder / "verification.json")["script"]["review_queue"])
            except (OSError, ValueError, KeyError):
                pass
        rows.append(row)
    return rows


@app.get("/api/knowledge-bases")
def knowledge_bases() -> list[dict[str, Any]]:
    return orchestrate.list_knowledge_bases()


def build_rubrics_job(
    job: Job,
    exam_id: str,
    key_bytes: bytes,
    key_name: str,
    kb_id: str,
    model: str,
    ollama_url: str,
    force: bool,
) -> None:
    """Agent 3a in the background: key + question paper (+ textbook evidence) -> rubrics."""
    try:
        job.publish("status", message="Checking Ollama connection…")
        check_ollama(ollama_url)
        saved = storage.load_json(storage.exam_dir(exam_id) / "questions.json")
        items = [
            QAItem(**{k: q.get(k) for k in ("qid", "part", "number", "question", "max_marks", "main", "or_group")})
            for q in saved["questions"]
        ]
        key_text = read_key_text(key_bytes, key_name)
        kb = None
        if kb_id:
            try:
                from pipeline.retrieval.search import KnowledgeBase

                kb = KnowledgeBase(kb_id, ollama_url=ollama_url)
            except (OSError, KeyError, ValueError):
                job.publish("status", message=f"Knowledge base '{kb_id}' not found; using the key only.")
        job.publish("status", message="Building rubrics…")
        payload = rubric_agent.build_rubrics(
            exam_id,
            items,
            key_text,
            kb=kb,
            llm_call=rubric_agent.default_llm_call(model, ollama_url),
            model=model,
            kb_id=kb_id if kb else "",
            force=force,
            progress=lambda rubric, position, total: job.publish(
                "rubric_ready", rubric=rubric.to_dict(), index=position, total=total
            ),
        )
        job.publish("complete", message="Rubrics ready for review.", exam_id=exam_id,
                    needs_review=[r["qid"] for r in payload["rubrics"] if r["needs_review"]])
    except Exception as exc:  # report any failure to the client instead of dying silently
        job.publish("job_error", message=str(exc))
    finally:
        with job.condition:
            job.done = True
            job.condition.notify_all()


@app.post("/api/exams/{exam_id}/rubrics")
async def create_rubrics(
    exam_id: str,
    key_file: UploadFile = File(...),
    kb_id: str = Form(DEFAULT_KB),
    model: str = Form(rubric_agent.DEFAULT_MODEL),
    ollama_url: str = Form(DEFAULT_OLLAMA_URL),
    force: bool = Form(False),
) -> dict[str, str]:
    try:
        questions = storage.exam_dir(exam_id) / "questions.json"
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid exam id.")
    if not questions.exists():
        raise HTTPException(
            status_code=404,
            detail="Unknown exam: run a job with its question paper first.",
        )
    data = await key_file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The key file is empty.")
    job_id = str(uuid.uuid4())
    job = Job()
    jobs[job_id] = job
    threading.Thread(
        target=build_rubrics_job,
        args=(job, exam_id, data, key_file.filename or "", kb_id, model, ollama_url, force),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/exams/{exam_id}/rubrics")
def get_rubrics(exam_id: str) -> dict[str, Any]:
    try:
        payload = rubric_agent.load_rubrics(exam_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid exam id.")
    if not payload:
        raise HTTPException(status_code=404, detail="No rubrics for this exam yet.")
    return payload


class RubricEdit(BaseModel):
    criteria: list[dict[str, Any]]


@app.put("/api/exams/{exam_id}/rubrics/{qid}")
def edit_rubric(exam_id: str, qid: str, edit: RubricEdit) -> dict[str, Any]:
    try:
        return rubric_agent.update_rubric(exam_id, qid, edit.criteria).to_dict()
    except KeyError:
        raise HTTPException(status_code=404, detail="No such question in this exam's rubrics.")
    except (rubric_agent.RubricError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/jobs/{job_id}/events")
def stream_events(job_id: str) -> StreamingResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    def event_stream():
        cursor = 0
        while True:
            with job.condition:
                while cursor >= len(job.events) and not job.done:
                    job.condition.wait(timeout=15)
                new_events = job.events[cursor:]
                cursor = len(job.events)
                finished = job.done and not new_events
            for item in new_events:
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
            if finished:
                break
            if not new_events:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
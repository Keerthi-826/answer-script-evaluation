from __future__ import annotations

import base64
import io
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

import fitz
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image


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
    options: dict[str, Any] = {"temperature": 0, "num_predict": max_new_tokens}
    if num_ctx:
        options["num_ctx"] = num_ctx
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": options,
    }
    if image is not None:
        payload["images"] = [image_as_base64(image)]
    chunks = []
    with requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json=payload,
        stream=True,
        timeout=1800,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            chunks.append(event.get("response", ""))
    return "".join(chunks).strip()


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


def process_job(
    job: Job,
    question_pdf: bytes,
    answer_pdf: bytes,
    model: str,
    ollama_url: str,
    max_width: int,
    max_height: int,
) -> None:
    try:
        job.publish("status", message="Checking Ollama connection…")
        check_ollama(ollama_url)

        question_ocr = ocr_pdf(
            job, question_pdf, "question", model, ollama_url, max_width, max_height
        )
        answer_ocr = ocr_pdf(
            job, answer_pdf, "answer", model, ollama_url, max_width, max_height
        )
        question_text = combine_pages(question_ocr, "QUESTION PAPER")
        answer_text = combine_pages(answer_ocr, "ANSWER BOOKLET")

        job.publish("status", message="Matching questions to answers…")
        matched = match_questions_and_answers(
            question_text, answer_text, model, ollama_url
        )
        job.publish(
            "matched",
            markdown=matched,
            question_text=question_text,
            answer_text=answer_text,
        )
        job.publish("complete", message="Matching complete.")
    except (RuntimeError, requests.RequestException, fitz.FileDataError) as exc:
        job.publish("job_error", message=str(exc))
    finally:
        with job.condition:
            job.done = True
            job.condition.notify_all()


@app.post("/api/jobs")
async def create_job(
    question_file: UploadFile = File(...),
    answer_file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    ollama_url: str = Form(DEFAULT_OLLAMA_URL),
    max_width: int = Form(1400),
    max_height: int = Form(1800),
) -> dict[str, str]:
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

    job_id = str(uuid.uuid4())
    job = Job()
    jobs[job_id] = job
    threading.Thread(
        target=process_job,
        args=(job, *pdfs, model, ollama_url, max_width, max_height),
        daemon=True,
    ).start()
    return {"job_id": job_id}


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
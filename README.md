# Answer Script Evaluation

A system that reads a **handwritten exam answer booklet**, matches every answer to its
question, **grades it against the teacher's marking scheme**, and has a **second model double-check the
marks** so a teacher only needs to look at the few questions where the two models disagree.

Everything runs on your own machine through [Ollama](https://ollama.com). No student data leaves the
computer.

```
question paper (PDF) ─┐
answer booklet (PDF) ─┼─►  Agent 1   ─►  Agent 2   ─►  Agent 3   ─►  Agent 4   ─►  Scorecard
marking scheme (txt) ─┘    read+match     retrieve +     grade          verify         + review queue
                                          build rubrics
```

---

## 1. What it does, in plain words

1. You upload the **question paper**, the **scanned answer booklet** and (optionally) the **marking scheme** (key).
2. **Agent 1** reads the handwriting with a vision model and works out which written answer belongs to which question.
3. **Agent 2** turns each question and its key into a **rubric** (a short list of marked points), using passages
   retrieved from the course textbooks to make the points precise.
4. **Agent 3** grades each answer against its rubric. The model only judges *"is this point present?"* and
   quotes the evidence; **code checks the quotes and does all the arithmetic**.
5. **Agent 4** re-grades the answers with a *different* model, checks diagram questions on the page images, and
   builds a **review queue**: the questions where the models disagree. The teacher decides those; the system
   never overwrites its own marks silently.
6. The web page shows a scorecard (per question, per part, total), the rubrics, the mapping, the source pages
   and the review screen. JSON and CSV can be downloaded.

---

## 2. Tech stack

| Layer | Technology |
|---|---|
| Backend API | Python 3.10+, **FastAPI**, Uvicorn, Server-Sent Events (live progress) |
| Frontend | **React 18** + **Vite 6** (plain JS/JSX, no UI framework) |
| Local LLMs | **Ollama**: `qwen3-vl:4b-instruct` (handwriting OCR, answer matching, page-image diagram check), `qwen3:4b-instruct-2507-q4_K_M` (rubrics and grading), `gemma3:4b` (independent verifier re-grade) |
| Embeddings | `bge-m3` (1024-dimensional) through Ollama |
| Retrieval | Local: **FAISS** + **BM25**; Supabase: **pgvector HNSW** + **BM25** hybrid search |
| PDF / images | PyMuPDF (render pages, read text), Pillow, optional Tesseract OCR for scanned textbooks |
| Text matching | RapidFuzz (fuzzy matching of answers to questions and pages) |
| Tests | **pytest** (backend), **Vitest** + jsdom + Testing Library (frontend) |
| Storage | Local files under `data/`, or optional Supabase storage for the textbook knowledge base |

---

## 3. Requirements

- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.com/download/windows) running on `http://localhost:11434`
- Roughly 10 GB of free disk for the models and 8 GB+ of RAM (a GPU makes it much faster)
- Optional: the [Tesseract binary](https://github.com/UB-Mannheim/tesseract/wiki) (`winget install UB-Mannheim.TesseractOCR`) if a textbook PDF is a scan with no text layer

Pull the models:

```powershell
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull bge-m3
ollama pull gemma3:4b
```

## 4. Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm install
```

### Build the knowledge base (textbooks), once

Agent 2 retrieves passages from textbooks. Put the textbook PDFs in `docs/` (they are git-ignored; the build
expects the two books named in `pipeline/retrieval/index.py`) and run:

```powershell
$env:PYTHONPATH = "."
python -m pipeline.retrieval.index --kb se-sommerville9-ghezzi2
```

This writes `data/kb/<kb_id>/` (`chunks.jsonl`, `faiss.index`, `bm25.pkl`, `manifest.json`). Chunks are about
300 words with 50 words of overlap, tagged with book, chapter, section and page range so every quote can be
cited. Without a knowledge base the system still grades; the rubrics just have no textbook support.

### Store the knowledge base in Supabase

The application still extracts/OCRs the PDFs, chunks the text, and creates embeddings. Set
`KB_STORAGE=supabase` to store the chunks, metadata, vectors, and manifest in Supabase instead of
writing the local KB index files. Dense candidates are retrieved with Supabase's pgvector HNSW index;
the application builds BM25 from downloaded chunk text, then combines and reranks both candidate sets.
Only candidate embeddings are fetched for cosine filtering and MMR. OCR and embedding caches remain
under `data/textbooks/`.

1. In Supabase, open **SQL Editor** and run [`supabase/kb_schema.sql`](./supabase/kb_schema.sql).
   If you already created the tables, rerun this script to add the search RPC functions; it will not
   delete the existing KB rows.
2. Copy `.env.example` to `.env` in the project root and fill in the project URL and server-side secret
   key (`sb_secret_...`). Do not use the publishable key, put the secret in frontend code, or commit it.
   The `.env` file is git-ignored.

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   $env:PYTHONPATH = "."
   ```

3. Install dependencies if needed. Ensure Ollama is running with `bge-m3`, then build both textbooks:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pipeline.retrieval.index --kb se-sommerville9-ghezzi2
   ```

   The builder finds the Sommerville and Ghezzi PDFs in `data/` or `data/textbooks/`. The resulting KB
   rows are stored in Supabase; the source PDFs and processing caches remain local.
4. Search the Supabase-backed KB from the application environment:

   ```powershell
   .\.venv\Scripts\python.exe -m pipeline.retrieval.search "what is the software crisis" -k 5
   ```

Unset `KB_STORAGE` or set it to `local` to use the original file-based KB. Supabase credentials are
required whenever `KB_STORAGE=supabase`.

Try a search from the terminal:

```powershell
python -m pipeline.retrieval.search "what is the software crisis" -k 5
```

## 5. Run

Run both from the project folder (`answer-script-evaluation`).

Backend (port **8000**):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000
```

Frontend (port **5173**), in a second terminal:

```powershell
npm run dev
```

Open **http://localhost:5173**. Ollama listens on 11434.

Settings can be changed with environment variables: `QWEN_MODEL` (OCR/matching model), `OLLAMA_URL`, `KB_ID`
(default knowledge base).

### Using the web app

1. Choose the question paper, the answer booklet and (recommended) the marking scheme.
2. Tick **Grade after mapping** to grade, and **Verify with a second model** to run Agent 4.
3. Pick the textbook set and press **Map and grade**. Progress bars and the scorecard fill in live.
4. Tabs: **Scorecard**, **Review (N)**, **Rubrics**, **Mapping**, **Source pages**.
   In **Rubrics**, use **Rebuild rubrics** with a marking scheme to regenerate saved, unedited rubrics;
   **Re-grade with these rubrics** only reuses what is currently saved.
5. **Earlier jobs** reopens a saved job. **Re-grade** re-runs grading on a saved mapping without redoing OCR.
   **Verify again** re-runs Agent 4 on a saved job.

---

## 6. Architecture and flow

```
                        ┌───────────────────────── React UI (src/) ─────────────────────────┐
                        │ upload form · live progress · Scorecard · Review · Rubrics · Pages │
                        └───────────────▲──────────────────────────────┬────────────────────┘
                                        │ SSE events                   │ REST
                        ┌───────────────┴──────────────────────────────▼────────────────────┐
                        │ FastAPI (app.py): jobs, events, evaluation, decisions, rubrics     │
                        └───┬───────────────┬────────────────┬──────────────────┬────────────┘
                            │               │                │                  │
                     ┌──────▼─────┐  ┌──────▼──────┐  ┌──────▼──────┐   ┌──────▼───────┐
                     │ Agent 1    │  │ Agents 2+3  │  │ Retrieval   │   │ Agent 4      │
                     │ OCR + map  │  │ rubric,grade│  │ FAISS+BM25  │   │ verify+review│
                     └──────┬─────┘  └──────┬──────┘  └──────┬──────┘   └──────┬───────┘
                            └───────────────┴────────────────┴─────────────────┘
                                     Ollama (local models)   ·   data/ (files)
```

### Agent 1: read and match (in `app.py`, `pipeline/mapping_parser.py`)

- Each PDF page is rendered to an image and transcribed by Qwen3-VL (`ocr_pdf`). Page text is saved in `ocr.json`.
- The model then maps answers to questions and produces Markdown (`mapping.md`).
- `mapping_parser.parse_question_paper` builds the **question skeleton** from the question paper: stable ids
  (`A-c`, `B-3b`), **marks**, main question, and **OR groups**. It understands marks written as `(4M)`, as a table
  column (`4M CO1 BL2`), or given once in the part heading (`5 × 2M = 10`).
- `parse_mapping` then gives each model entry to the skeleton question whose *text* matches best (fuzzy matching,
  so ambiguous labels like `b)` do not matter). Result: `items.json`.
- `exam_summary` computes the countable total. For an OR group the higher-scoring side counts once.

### Agent 2: retrieval and rubrics (`pipeline/retrieval/`, `pipeline/evaluation/rubric.py`, `key_parser.py`)

- `key_parser` reads the marking scheme into a per-question key.
- `rubric.py` builds a rubric per question: criteria with marks that add up exactly to the question's marks.
  Criteria can be single points or **"any N of these"** lists (counted by code). The LLM writes the rubric from
  the key plus retrieved textbook evidence; a heuristic fallback exists if the model fails. Rubrics are saved per
  exam in `data/exams/<exam_id>/` and can be viewed and edited in the Rubrics tab.
- `structural.py` handles structural facts (for example which parts are diagrams).

### Agent 3: grading (`pipeline/evaluation/grader.py`, `scoring.py`, `evaluate.py`)

- The model returns, per criterion, a verdict (`full` / `partial` / `none`) and a **verbatim quote**. Code checks
  that every quote really appears in the student's answer (otherwise `unverified_quote` is flagged).
- `scoring.py` does all the maths: partial credit factor 0.75, full marks once 60% of the points are met (teachers
  give full marks to adequate answers), 0.5 credit for reasonable items not on the key (`unsourced_alternative`),
  rounding to the nearest 0.5, and the OR rule.
- **Diagram rule:** if a diagram is drawn, the diagram criteria receive full credit (`diagram_credited`).
- Every question gets a status (`graded`, `not_attempted`, `grading_failed`), flags and a justification.
  Result: `evaluation.json`.

### Agent 4: verification and review (`pipeline/verification/`)

Designed as a **disagreement detector, not a second grader** (measured: the verifier alone is less accurate than the
grader, but its disagreements catch most of the grader's wrong marks).

1. `select.py` picks which questions to check (all attempted ones, plus reasons such as low score, unsure flags,
   diagram questions, and a random audit sample).
2. `regrade.py` re-grades them with Gemma 3 through the **same** grader code and scoring; it never sees the
   first marks.
3. `vision.py` shows the booklet page images to Qwen3-VL for diagram questions ("is a diagram drawn, and which parts?").
   `pages.py` finds which booklet pages hold an answer.
4. `reconcile.py` compares the marks: *agree* (within 0.5), *minor*, or *disputed* (at least 1 mark or more than
   25% of the question). Disputed or vision-mismatched questions go to the **review queue**, ordered by priority.
   A policy decides what the shown mark is: `flag_only` (default: grader's mark stands), `mean`, or `higher`.
5. `verify.py` stores teacher **decisions** separately in `decisions.json`. `evaluation.json` is never edited;
   `effective_evaluation` layers the policy and decisions on top and records where each mark came from
   (`grader`, `verifier_policy` or `teacher`).

### Live progress

The backend publishes Server-Sent Events (`status`, `items_parsed`, rubric/grade progress, `scorecard`,
`verification_started`, `question_verified`, `vision_checked`, `verification_done`, `complete`, `job_error`) on
`GET /api/jobs/{id}/events`. The React app listens and renders as they arrive. A failure in Agent 4 never fails
the job; the grades are already saved.

---

## 7. Project layout

```
app.py                      FastAPI app: jobs, SSE, evaluation, decisions, rubrics, page images
pipeline/
  llm.py                    One wrapper around Ollama (text, images, JSON-schema output)
  storage.py                Files under data/ (jobs, exams, knowledge bases)
  mapping_parser.py         Question-paper parsing, answer matching, totals
  orchestrate.py            Runs rubrics + grading for a job and publishes events
  export.py                 CSV export (with verifier columns)
  realdata.py               Tools to evaluate against real teacher-marked scripts
  retrieval/                Textbook extraction, chunking, FAISS+BM25 index and search
  evaluation/               key_parser, rubric (Agent 2), grader + scoring (Agent 3)
  verification/             select, regrade, vision, reconcile, verify, run (Agent 4)
src/                        React app (App.jsx, review.jsx, components.jsx, api.js, styles.css)
tests/                      pytest suite (backend), src/*.test.jsx for the frontend
docs/                       Plans, calibration reports, textbooks, sample scripts (mostly git-ignored)
data/                       Runtime data (git-ignored): kb/, exams/, jobs/, real/
```

What is saved for a job (`data/jobs/<job_id>/`): `ocr.json`, `mapping.md`, `items.json`, `evaluation.json`,
`answer.pdf`, `verification.json`, `decisions.json`. Jobs saved before a parser fix are repaired automatically
when opened.

## 8. REST API (summary)

| Method and path | Purpose |
|---|---|
| `POST /api/jobs` | Start a job (question PDF, answer PDF, optional key; flags `grade`, `verify`, `verify_policy`, models, `kb_id`) |
| `GET /api/jobs/{id}/events` | Live progress (SSE) |
| `GET /api/jobs` | Saved jobs with a short summary and review-queue size |
| `POST /api/jobs/{id}/evaluate` | Re-grade a saved mapping |
| `GET /api/jobs/{id}/evaluation` | Scorecard (`?format=csv`, `?effective=false` for the grader's raw result) |
| `POST /api/jobs/{id}/verify` | Run Agent 4 again on a saved job |
| `GET /api/jobs/{id}/verification` | Verifier results, review queue, decisions |
| `PUT` / `DELETE /api/jobs/{id}/decisions/{qid}` | Save or undo the teacher's mark for a question |
| `GET /api/jobs/{id}/pages/{n}` | A booklet page as an image |
| `GET` / `POST /api/exams/{id}/rubrics`, `PUT .../{qid}` | View, rebuild or edit rubrics |
| `GET /api/knowledge-bases`, `GET /api/health` | Available textbook sets, health check |

## 9. Command-line tools

All from the project folder with `$env:PYTHONPATH = "."`.

```powershell
python -m pipeline.retrieval.index --kb se-sommerville9-ghezzi2     # build the knowledge base
python -m pipeline.retrieval.search "query" -k 5                    # search it
python -m pipeline.retrieval.evaluate                               # measure retrieval quality
python -m pipeline.evaluation.evaluate --job <job_id>               # grade a saved job
python -m pipeline.verification.regrade --help                      # run the verifier from the terminal
python -m pipeline.realdata --help                                  # OCR / match / grade / report on real scripts
```

## 10. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q      # backend (about 257 tests, no Ollama needed except tests/test_retrieval_live.py)
npm test                                     # frontend (Vitest)
npm run build                                # production build check
```

The backend tests use fake models, so they run without Ollama. `test_retrieval_live.py` needs Ollama and a built
knowledge base.

## 11. Known limits

- Small local models make mistakes; that is why a human review queue exists. Marks are suggestions until a teacher confirms them.
- Handwriting OCR and diagram understanding depend on scan quality.
- A question whose grading fails shows 0 marks and a `grading failed` flag; use **Re-grade**.
- Verification adds roughly 15 to 30 minutes per script on a laptop.
- Calibration is tuned for one subject (Software Engineering); other subjects need their own textbooks and a recheck.

## 12. Troubleshooting

- **"Ollama is not reachable"**: start Ollama and check `http://localhost:11434`.
- **Model not found**: run the `ollama pull` commands in section 3.
- **Marks show `/ 0` or the total looks too low**: the paper's marks column was not read in an older run; reopen the
  job (it repairs itself) or re-run it.
- **No textbook choice in the dropdown**: build the knowledge base (section 4).
- **A page is blank in the Review tab**: the booklet PDF must still be in `data/jobs/<id>/answer.pdf`.

import json
import time
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import app as app_module
from pipeline import export, orchestrate, storage
from pipeline.evaluation import evaluate as E
from pipeline.evaluation import rubric as R
from pipeline.mapping_parser import QAItem, parse_question_paper

FIX = Path(__file__).parent / "fixtures"
QP = (FIX / "QP.txt").read_text(encoding="utf-8")
KEY = (FIX / "Key.txt").read_text(encoding="utf-8")
GOOD_RUBRIC = {"criteria": [{"point": "Gives the key's points", "kind": "all", "n": 1, "accepted": []}]}

MAPPING = """## Question a
Mention any two characteristics of a good software product.
**Answer:** Reliability and maintainability are two good characteristics.

## Question 1.a
Explain the Generic Process Framework of Software Engineering. (4M)
**Answer:** The framework has communication, planning, modeling, construction and deployment.

## Question 2.a
Explain the Spiral Model and Agile Scrum Model. (4M)
**Answer:** The spiral model is risk driven and scrum uses sprints.
"""


def judge(prompt, schema):
    """A fake grader model: full credit, quoting the first words of the student's answer."""
    if "LISTED ITEMS" in prompt:
        return {"items": []}
    answer = prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
    ids = [ln.split(" ", 1)[0] for ln in prompt.split("RUBRIC:\n", 1)[1].split("\n\nTEXTBOOK", 1)[0].splitlines()
           if ln[:1] == "c"]
    quote = " ".join(answer.split()[:4])
    return {"analysis": "ok", "criteria": [{"id": i, "verdict": "full", "quote": quote, "items": []} for i in ids],
            "extra_credit": [], "justification": "Looks right."}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "check_ollama", lambda url: None)
    monkeypatch.setattr(orchestrate.rubric_agent, "default_llm_call", lambda m, u: (lambda p, s: GOOD_RUBRIC))
    monkeypatch.setattr(orchestrate.grader, "default_llm_call", lambda m, u: judge)
    return tmp_path


def make_items():
    items = parse_question_paper(QP)
    by = {i.qid: i for i in items}
    by["A-a"].answer = "Reliability and maintainability are two good characteristics."
    by["B-1a"].answer = "The framework has communication, planning, modeling, construction and deployment."
    by["B-2a"].answer = "The spiral model is risk driven and scrum uses sprints."
    for i in items:
        i.match_score = 100.0
    return items


def collect():
    events = []
    return events, lambda event, **data: events.append((event, data))


# ---------------------------------------------------------------- helpers


def test_find_matching_exam_reuses_a_slightly_different_ocr(env):
    items = parse_question_paper(QP)
    questions = [{k: getattr(i, k) for k in ("qid", "part", "number", "question", "max_marks", "main", "or_group")}
                 for i in items]
    storage.save_json(storage.exam_dir("abc123abc123") / "questions.json", {"exam_id": "abc123abc123", "questions": questions})
    noisy = [dict(q, question=q["question"].replace("Explain", "Explan").replace("software", "sofware")) for q in questions]
    assert storage.find_matching_exam(noisy) == "abc123abc123"
    other = [dict(q, question="A completely different question about cooking pasta") for q in questions]
    assert storage.find_matching_exam(other) is None
    assert storage.find_matching_exam(questions[:5]) is None  # a different set of questions
    assert storage.find_matching_exam([]) is None


def test_parse_boundaries():
    assert orchestrate.parse_boundaries("12, 15;18.5, x") == (12.0, 15.0, 18.5)
    assert orchestrate.parse_boundaries("") == ()


def test_csv_export_has_every_question_and_the_totals():
    ev = {"questions": [{"qid": "A-a", "part": "A", "question": "Q, with comma", "status": "graded", "counted": True,
                         "max_marks": 2, "awarded": 1.5, "flags": ["unverified_quote", "boundary"], "justification": "ok"}],
          "totals": {"A": 1.5, "overall": 1.5, "max": 30}, "flags": ["or_mixed"]}
    text = export.evaluation_to_csv(ev)
    rows = list(__import__("csv").reader(text.lstrip("﻿").splitlines()))
    assert rows[0][:3] == ["qid", "part", "question"] and rows[1][2] == "Q, with comma"
    assert rows[1][4] == "yes" and rows[1][7] == "unverified_quote; boundary"
    assert ["total overall", "", "", "", "", "", "1.5"] in rows and ["exam flag", "", "or_mixed"] in rows
    assert text.startswith("﻿")


def test_knowledge_base_listing(env):
    assert orchestrate.list_knowledge_bases() == []
    folder = storage.DATA_DIR / "kb" / "my-kb"
    folder.mkdir(parents=True)
    storage.save_json(folder / "manifest.json", {"chunks": 12, "created": "2026-01-01",
                                                 "books": [{"book_id": "b1", "cite": "B 1e", "title": "T", "chunks": 12}]})
    (storage.DATA_DIR / "kb" / "broken").mkdir()  # no manifest: ignored
    [kb] = orchestrate.list_knowledge_bases()
    assert kb["kb_id"] == "my-kb" and kb["chunks"] == 12 and kb["books"][0]["cite"] == "B 1e"


# ---------------------------------------------------------------- run_evaluation


def test_run_evaluation_builds_rubrics_grades_saves_and_publishes(env):
    events, publish = collect()
    ev = orchestrate.run_evaluation(job_id="job1", exam_id="exam1", items=make_items(), key_text=KEY, kb_id="",
                                    grader_model="m", ollama_url="http://x", publish=publish)
    names = [e for e, _ in events]
    assert names.count("rubric_ready") == 15 and names.count("question_graded") == 15
    assert names.index("rubric_ready") < names.index("question_graded") and names[-1] == "scorecard"
    assert ev["totals"]["overall"] > 0 and ev["totals"]["max"] == 30 and ev["exam_id"] == "exam1"
    saved = storage.load_json(storage.DATA_DIR / "jobs" / "job1" / "evaluation.json")
    assert saved["totals"] == ev["totals"] and len(saved["questions"]) == 15
    assert not (storage.DATA_DIR / "jobs" / "job1" / "evaluation.partial.json").exists()
    assert (storage.DATA_DIR / "exams" / "exam1" / "rubrics.json").exists()


def test_without_a_key_saved_rubrics_are_reused(env):
    items = make_items()
    R.build_rubrics("exam1", items, KEY, llm_call=None)
    events, publish = collect()
    ev = orchestrate.run_evaluation(job_id="job2", exam_id="exam1", items=items, key_text="", kb_id="",
                                    grader_model="m", ollama_url="http://x", publish=publish)
    names = [e for e, _ in events]
    assert "rubrics_loaded" in names and "rubric_ready" not in names and ev is not None


def test_without_a_key_or_rubrics_nothing_is_graded(env):
    events, publish = collect()
    ev = orchestrate.run_evaluation(job_id="job3", exam_id="nope", items=make_items(), key_text="", kb_id="",
                                    grader_model="m", ollama_url="http://x", publish=publish)
    assert ev is None and any("No marking scheme" in d.get("message", "") for _, d in events)
    assert not (storage.DATA_DIR / "jobs" / "job3" / "evaluation.json").exists()


def test_a_missing_knowledge_base_is_reported_and_grading_still_runs(env):
    events, publish = collect()
    ev = orchestrate.run_evaluation(job_id="job4", exam_id="exam4", items=make_items(), key_text=KEY, kb_id="nope",
                                    grader_model="m", ollama_url="http://x", publish=publish)
    assert ev is not None and ev["kb_id"] == "" and any("not found" in d.get("message", "") for _, d in events)


# ---------------------------------------------------------------- the web job end to end


def pdf_bytes():
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "x")
    return doc.tobytes()


@pytest.fixture()
def client(env, monkeypatch):
    monkeypatch.setattr(app_module, "ocr_pdf", lambda job, pdf, doc, *a: [QP] if doc == "question" else ["answers"])
    monkeypatch.setattr(app_module, "match_questions_and_answers", lambda *a: MAPPING)
    return TestClient(app_module.app)


def wait(job_id, timeout=30):
    job = app_module.jobs[job_id]
    end = time.time() + timeout
    while not job.done and time.time() < end:
        time.sleep(0.05)
    assert job.done, "job did not finish"
    return job


def start(client, key=True, **data):
    files = {"question_file": ("q.pdf", pdf_bytes(), "application/pdf"),
             "answer_file": ("a.pdf", pdf_bytes(), "application/pdf")}
    if key:
        files["key_file"] = ("Key.txt", KEY.encode(), "text/plain")
    r = client.post("/api/jobs", files=files, data=data)
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def test_a_job_with_a_key_maps_grades_and_scores(client):
    job_id = start(client, kb_id="")
    job = wait(job_id)
    names = [e["event"] for e in job.events]
    assert "job_error" not in names, job.events[-1]
    assert names.index("matched") < names.index("items_parsed") < names.index("rubric_ready")
    assert names.count("question_graded") == 15 and names[-1] == "complete"
    # the scorecard comes first; verification (agent 4) follows it, so marks can be read while it runs
    assert names.index("scorecard") < names.index("verification_started") < names.index("verification_done")
    assert job.events[-1]["data"]["message"] == "Evaluation complete."
    card = next(e["data"]["evaluation"] for e in job.events if e["event"] == "scorecard")
    assert card["totals"]["max"] == 30 and card["totals"]["A"] == 2 and card["totals"]["B"] == 4
    assert card["or_choices"]["B-UNIT-I"]["counted"] == "B-1"  # 1a and 2a both earn 4: the tie goes to the first side


def test_get_evaluation_json_and_csv(client):
    job_id = start(client, kb_id="")
    wait(job_id)
    body = client.get(f"/api/jobs/{job_id}/evaluation").json()
    assert body["job_id"] == job_id and len(body["questions"]) == 15
    csv = client.get(f"/api/jobs/{job_id}/evaluation?format=csv")
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv.headers["content-disposition"] and "A-a" in csv.text
    assert client.get(f"/api/jobs/{job_id}/evaluation?format=xml").status_code == 400
    assert client.get("/api/jobs/does-not-exist/evaluation").status_code == 404
    assert client.get("/api/jobs/..%2Fetc/evaluation").status_code in (400, 404)


def test_rerun_grading_from_the_saved_mapping_without_ocr(client, monkeypatch):
    job_id = start(client, kb_id="")
    wait(job_id)
    before = client.get(f"/api/jobs/{job_id}/evaluation").json()
    monkeypatch.setattr(app_module, "ocr_pdf", lambda *a, **k: pytest.fail("OCR must not run again"))
    r = client.post(f"/api/jobs/{job_id}/evaluate", data={"kb_id": ""})  # no key: saved rubrics are used
    assert r.status_code == 200 and r.json()["source_job"] == job_id and r.json()["job_id"] != job_id
    job = wait(r.json()["job_id"])
    names = [e["event"] for e in job.events]
    assert "job_error" not in names, job.events[-1]
    assert "rubrics_loaded" in names and names.count("question_graded") == 15 and names[-1] == "complete"
    assert client.get(f"/api/jobs/{job_id}/evaluation").json()["totals"] == before["totals"]


def test_rerun_with_unknown_job_and_with_a_new_key(client):
    assert client.post("/api/jobs/unknown/evaluate", data={}).status_code == 404
    job_id = start(client, kb_id="")
    wait(job_id)
    r = client.post(f"/api/jobs/{job_id}/evaluate", data={"kb_id": "", "rebuild_rubrics": "true"},
                    files={"key_file": ("Key.txt", KEY.encode(), "text/plain")})
    names = [e["event"] for e in wait(r.json()["job_id"]).events]
    assert names.count("rubric_ready") == 15 and names[-1] == "complete"


def test_a_job_without_a_key_or_saved_rubrics_only_maps(client):
    job = wait(start(client, key=False, kb_id=""))
    names = [e["event"] for e in job.events]
    assert "question_graded" not in names and names[-1] == "complete"
    assert job.events[-1]["data"]["message"] == "Matching complete."
    assert any("No marking scheme" in e["data"].get("message", "") for e in job.events if e["event"] == "status")


def test_a_second_upload_of_the_same_paper_reuses_the_rubrics(client, monkeypatch):
    first = wait(start(client, kb_id=""))
    exam_1 = next(e["data"]["exam_id"] for e in first.events if e["event"] == "items_parsed")
    noisy = QP.replace("Explain", "Explan", 2)
    monkeypatch.setattr(app_module, "ocr_pdf", lambda job, pdf, doc, *a: [noisy] if doc == "question" else ["answers"])
    second = wait(start(client, key=False, kb_id=""))  # no key this time
    exam_2 = next(e["data"]["exam_id"] for e in second.events if e["event"] == "items_parsed")
    assert exam_1 == exam_2
    names = [e["event"] for e in second.events]
    assert "rubrics_loaded" in names and names.count("question_graded") == 15


def test_grading_can_be_switched_off(client):
    job = wait(start(client, grade="false", kb_id=""))
    assert "question_graded" not in [e["event"] for e in job.events]


def test_grading_failure_is_reported_but_the_mapping_is_kept(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(orchestrate.grader, "default_llm_call", boom)
    job = wait(start(client, kb_id=""))
    names = [e["event"] for e in job.events]
    assert "matched" in names and "items_parsed" in names and names[-1] == "job_error"
    assert "Grading failed: model crashed" in job.events[-1]["data"]["message"]


def test_list_jobs_and_knowledge_bases(client):
    job_id = start(client, kb_id="")
    wait(job_id)
    rows = client.get("/api/jobs").json()
    row = next(r for r in rows if r["job_id"] == job_id)
    assert row["has_items"] and row["has_evaluation"] and row["totals"]["max"] == 30
    assert client.get("/api/knowledge-bases").json() == []

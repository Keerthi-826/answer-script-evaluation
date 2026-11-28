"""Agent 4 in the web job and the API: events, saved files, decisions, CSV, re-verification."""

import csv
import time

import pytest
from fastapi.testclient import TestClient

import app as app_module
from pipeline import export, orchestrate, storage
from pipeline.verification import run as verification_run
from pipeline.verification import verify as verification_store

import test_orchestrate as TO  # shared fixtures: fake grader, question paper, key, PDFs

KEY_Q = "A-a"


def verifier_judge(prompt, schema):
    """A fake verifier (Gemma): disagrees with the grader on question A-a only (it finds nothing there)."""
    if "Mention any two characteristics" in prompt:
        return {"analysis": "none", "criteria": [{"id": "c1", "verdict": "none", "quote": "", "items": []}],
                "extra_credit": [], "justification": "nothing relevant"}
    return TO.judge(prompt, schema)


@pytest.fixture()
def client(TO_env, monkeypatch):
    monkeypatch.setattr(app_module, "ocr_pdf", lambda job, pdf, doc, *a: [TO.QP] if doc == "question" else ["answers"])
    monkeypatch.setattr(app_module, "match_questions_and_answers", lambda *a: TO.MAPPING)

    def by_model(model, url):
        return verifier_judge if "gemma" in model else TO.judge

    monkeypatch.setattr(orchestrate.grader, "default_llm_call", by_model)
    return TestClient(app_module.app)


@pytest.fixture()
def TO_env(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "check_ollama", lambda url: None)
    monkeypatch.setattr(orchestrate.rubric_agent, "default_llm_call", lambda m, u: (lambda p, s: TO.GOOD_RUBRIC))
    return tmp_path


def events(job_id):
    job = TO.wait(job_id)
    return job, [e["event"] for e in job.events]


def test_the_job_verifies_after_the_scorecard_and_saves_files(client):
    job_id = TO.start(client, kb_id="")
    job, names = events(job_id)
    assert "job_error" not in names
    assert names.index("scorecard") < names.index("verification_started") < names.index("verification_done")
    assert names.count("question_verified") == 3 and names[-1] == "complete"  # the 3 answered questions
    folder = storage.DATA_DIR / "jobs" / job_id
    assert (folder / "answer.pdf").exists() and (folder / "verification.json").exists()
    verification = client.get(f"/api/jobs/{job_id}/verification").json()
    by = {q["qid"]: q for q in verification["questions"]}
    assert by["A-a"]["agreement"] == "disputed" and by["A-a"]["needs_review"]
    assert by["B-1a"]["agreement"] == "agree" and not by["B-1a"]["needs_review"]
    assert verification["script"]["review_queue"] == ["A-a"] and verification["policy"] == "flag_only"
    assert verification["decisions"] == {}


def test_verify_false_skips_agent_4(client):
    job_id = TO.start(client, kb_id="", verify="false")
    _, names = events(job_id)
    assert "verification_started" not in names and names[-1] == "complete"
    assert client.get(f"/api/jobs/{job_id}/verification").status_code == 404


def test_a_verifier_failure_never_fails_the_job(client, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("gemma is not installed")

    monkeypatch.setattr(app_module, "run_verification", boom)
    job_id = TO.start(client, kb_id="")
    job, names = events(job_id)
    assert "job_error" not in names and names[-1] == "complete"
    assert any("Verification skipped" in e["data"].get("message", "") for e in job.events if e["event"] == "status")
    assert client.get(f"/api/jobs/{job_id}/evaluation").status_code == 200  # the grades are intact


def test_a_bad_policy_is_rejected_before_any_work(client):
    files = {"question_file": ("q.pdf", TO.pdf_bytes(), "application/pdf"),
             "answer_file": ("a.pdf", TO.pdf_bytes(), "application/pdf")}
    r = client.post("/api/jobs", files=files, data={"verify_policy": "average"})
    assert r.status_code == 400 and "flag_only" in r.json()["detail"]


def test_the_graders_evaluation_is_never_edited_but_the_scorecard_shows_decisions(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    folder = storage.DATA_DIR / "jobs" / job_id
    original = storage.load_json(folder / "evaluation.json")
    grader_mark = next(q["awarded"] for q in original["questions"] if q["qid"] == "A-a")
    r = client.put(f"/api/jobs/{job_id}/decisions/A-a", json={"awarded": 2.0, "reason": "correct answer"})
    assert r.status_code == 200
    shown = {q["qid"]: q for q in r.json()["questions"]}["A-a"]
    assert shown["awarded"] == 2.0 and shown["mark_source"] == "teacher" and shown["grader_awarded"] == grader_mark
    assert storage.load_json(folder / "evaluation.json") == original  # untouched
    raw = client.get(f"/api/jobs/{job_id}/evaluation?effective=false").json()
    assert {q["qid"]: q for q in raw["questions"]}["A-a"]["awarded"] == grader_mark
    shown_total = client.get(f"/api/jobs/{job_id}/evaluation").json()["totals"]["overall"]
    assert shown_total >= raw["totals"]["overall"]
    assert client.get(f"/api/jobs/{job_id}/verification").json()["decisions"]["A-a"]["reason"] == "correct answer"
    assert client.delete(f"/api/jobs/{job_id}/decisions/A-a").status_code == 200
    back = {q["qid"]: q for q in client.get(f"/api/jobs/{job_id}/evaluation").json()["questions"]}["A-a"]
    assert back["mark_source"] == "grader"


def test_decisions_are_validated(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    assert client.put(f"/api/jobs/{job_id}/decisions/A-a", json={"awarded": 5}).status_code == 400  # above the maximum
    assert client.put(f"/api/jobs/{job_id}/decisions/A-a", json={"awarded": 1.3}).status_code == 400
    assert client.put(f"/api/jobs/{job_id}/decisions/Z-9", json={"awarded": 1}).status_code == 404
    assert client.put("/api/jobs/not-a-job/decisions/A-a", json={"awarded": 1}).status_code == 404


def test_csv_has_the_verifier_columns_and_the_review_queue(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    client.put(f"/api/jobs/{job_id}/decisions/A-a", json={"awarded": 1.5, "reason": "partly right"})
    text = client.get(f"/api/jobs/{job_id}/evaluation?format=csv").text
    rows = list(csv.reader(text.lstrip("﻿").splitlines()))
    header = rows[0]
    assert header[-7:] == export.VERIFIED_COLUMNS
    a = next(r for r in rows if r and r[0] == "A-a")
    col = {name: a[i] for i, name in enumerate(header)}
    assert col["mark_source"] == "teacher" and col["verifier_awarded"] == "0.0" and col["agreement"] == "disputed"
    assert col["needs_review"] == "yes" and col["teacher_reason"] == "partly right" and col["awarded"] == "1.5"
    assert any(r and r[0] == "review queue" for r in rows)
    plain = client.get(f"/api/jobs/{job_id}/evaluation?format=csv&effective=false").text
    assert plain.lstrip("﻿").splitlines()[0].split(",")[-1] == "justification"  # no extra columns


def test_verify_again_runs_on_the_saved_job_and_lists_the_queue(client):
    job_id = TO.start(client, kb_id="", verify="false")
    events(job_id)
    row = next(j for j in client.get("/api/jobs").json() if j["job_id"] == job_id)
    assert row["has_verification"] is False
    r = client.post(f"/api/jobs/{job_id}/verify", data={"kb_id": "", "verifier_model": "gemma3:4b"})
    assert r.status_code == 200 and r.json()["source_job"] == job_id
    job, names = events(r.json()["job_id"])
    assert "job_error" not in names and names[-1] == "complete" and "verification_done" in names
    row = next(j for j in client.get("/api/jobs").json() if j["job_id"] == job_id)
    assert row["has_verification"] is True and row["review_queue"] == 1
    assert client.post("/api/jobs/not-a-job/verify", data={}).status_code == 404
    assert client.post(f"/api/jobs/{job_id}/verify", data={"verify_policy": "x"}).status_code == 400


def test_the_policy_changes_the_mark_only_on_a_dispute_and_says_so(client):
    job_id = TO.start(client, kb_id="", verify_policy="mean")
    events(job_id)
    ev = {q["qid"]: q for q in client.get(f"/api/jobs/{job_id}/evaluation").json()["questions"]}
    assert ev["A-a"]["mark_source"] == "verifier_policy" and ev["A-a"]["awarded"] < ev["A-a"]["grader_awarded"]
    assert ev["B-1a"]["mark_source"] == "grader"


def test_a_failed_verifier_answer_is_not_checked_rather_than_a_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    items = TO.make_items()
    payload = __import__("pipeline.evaluation.rubric", fromlist=["x"]).build_rubrics("e", items, TO.KEY, llm_call=None)
    from pipeline.evaluation.evaluate import evaluate_script
    evaluation = evaluate_script(items, payload, kb=None, llm_call=TO.judge, model="m", job_id="j", exam_id="e")

    def broken(prompt, schema):
        raise __import__("pipeline.llm", fromlist=["x"]).LLMError("model gone")

    published = []
    out = verification_run.run_verification(
        job_id="j", evaluation=evaluation, items=items, rubrics_payload=payload, answer_pages=[], answer_pdf=None,
        ollama_url="http://x", publish=lambda e, **d: published.append(e), llm_call=broken, folder=tmp_path)
    assert all(q["agreement"] == "not_checked" for q in out["questions"])
    assert out["script"]["review_queue"] == [] and (tmp_path / "verification.json").exists()


def test_the_verification_carries_what_the_review_screen_shows(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    by = {q["qid"]: q for q in client.get(f"/api/jobs/{job_id}/verification").json()["questions"]}
    a = by["A-a"]
    assert a["question"].startswith("Mention any two") and "Reliability" in a["answer"]
    assert a["grader_justification"] and "answer_pages" in a and a["regrade"]["justification"]


def test_booklet_pages_are_served_as_images(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    page = client.get(f"/api/jobs/{job_id}/pages/1")
    assert page.status_code == 200 and page.headers["content-type"] == "image/png" and page.content[:4] == b"\x89PNG"
    assert client.get(f"/api/jobs/{job_id}/pages/2").status_code == 404   # the test booklet has one page
    assert client.get(f"/api/jobs/{job_id}/pages/0").status_code == 404
    assert client.get("/api/jobs/no-such-job/pages/1").status_code == 404
    (storage.DATA_DIR / "jobs" / job_id / "answer.pdf").write_bytes(b"not a pdf")
    assert client.get(f"/api/jobs/{job_id}/pages/1").status_code == 404
    (storage.DATA_DIR / "jobs" / job_id / "answer.pdf").unlink()
    assert client.get(f"/api/jobs/{job_id}/pages/1").status_code == 404


def test_a_job_saved_with_unread_marks_is_repaired_when_opened(client):
    job_id = TO.start(client, kb_id="")
    events(job_id)
    folder = storage.DATA_DIR / "jobs" / job_id
    saved = storage.load_json(folder / "items.json")
    expected = {i["qid"]: i["max_marks"] for i in saved["items"]}
    for i in saved["items"]:
        i["max_marks"] = None  # how jobs were saved before the marks column could be read
    saved["summary"]["countable_total"] = 0.0
    (folder / "items.json").write_text(__import__("json").dumps(saved), encoding="utf-8")
    ev = client.get(f"/api/jobs/{job_id}/evaluation").json()
    assert {q["qid"]: q["max_marks"] for q in ev["questions"]} == expected
    assert ev["totals"]["max"] == storage.load_json(folder / "items.json")["summary"]["countable_total"]

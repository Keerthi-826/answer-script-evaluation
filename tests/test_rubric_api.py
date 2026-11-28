import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from pipeline import storage
from pipeline.mapping_parser import exam_summary, parse_question_paper

FIX = Path(__file__).parent / "fixtures"
QP = (FIX / "QP.txt").read_text(encoding="utf-8")
KEY = (FIX / "Key.txt").read_bytes()
GOOD = {"criteria": [{"point": "Gives the key's points", "kind": "all", "n": 1, "accepted": []}]}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "check_ollama", lambda url: None)
    monkeypatch.setattr(app_module.rubric_agent, "default_llm_call", lambda m, u: (lambda p, s: GOOD))
    items = parse_question_paper(QP)
    exam_id = storage.exam_id_for(QP)
    storage.save_json(
        storage.exam_dir(exam_id) / "questions.json",
        {"exam_id": exam_id, "summary": exam_summary(items),
         "questions": [{k: getattr(i, k) for k in ("qid", "part", "number", "question", "max_marks", "main", "or_group")} for i in items]},
    )
    c = TestClient(app_module.app)
    c.exam_id = exam_id
    return c


def wait_done(job_id, timeout=20):
    job = app_module.jobs[job_id]
    end = time.time() + timeout
    while not job.done and time.time() < end:
        time.sleep(0.05)
    assert job.done
    return job


def test_build_rubrics_over_the_api(client):
    r = client.post(f"/api/exams/{client.exam_id}/rubrics", files={"key_file": ("Key.txt", KEY)},
                    data={"kb_id": "no-such-kb"})
    assert r.status_code == 200
    job = wait_done(r.json()["job_id"])
    names = [e["event"] for e in job.events]
    assert "job_error" not in names, job.events[-1]
    assert names.count("rubric_ready") == 15 and names[-1] == "complete"
    assert any("not found" in e["data"].get("message", "") for e in job.events if e["event"] == "status")

    got = client.get(f"/api/exams/{client.exam_id}/rubrics")
    assert got.status_code == 200
    body = got.json()
    assert len(body["rubrics"]) == 15 and body["summary"]["countable_total"] == 30
    assert all(abs(sum(c["marks"] for c in r["criteria"]) - r["max_marks"]) < 0.01 for r in body["rubrics"])


def test_teacher_edit_is_validated_and_saved(client):
    wait_done(client.post(f"/api/exams/{client.exam_id}/rubrics", files={"key_file": ("Key.txt", KEY)},
                          data={"kb_id": ""}).json()["job_id"])
    url = f"/api/exams/{client.exam_id}/rubrics/A-a"
    bad = client.put(url, json={"criteria": [{"kind": "all", "point": "x", "marks": 5}]})
    assert bad.status_code == 422 and "add up" in bad.json()["detail"]
    ok = client.put(url, json={"criteria": [{"kind": "all", "point": "Anything sensible", "marks": 2}]})
    assert ok.status_code == 200 and ok.json()["edited"] is True
    assert client.get(f"/api/exams/{client.exam_id}/rubrics").json()["rubrics"][0]["edited"] is True
    assert client.put(f"/api/exams/{client.exam_id}/rubrics/Z-9", json={"criteria": []}).status_code == 404


def test_errors(client):
    assert client.get("/api/exams/unknown/rubrics").status_code == 404
    assert client.get("/api/exams/..%2Fescape/rubrics").status_code in (400, 404)
    r = client.post("/api/exams/unknown/rubrics", files={"key_file": ("k.txt", b"x")})
    assert r.status_code == 404
    r = client.post(f"/api/exams/{client.exam_id}/rubrics", files={"key_file": ("k.txt", b"")})
    assert r.status_code == 400

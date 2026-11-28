from pathlib import Path

import app as app_module
from pipeline import storage

QP = (Path(__file__).parent / "fixtures" / "QP.txt").read_text(encoding="utf-8")

MAPPING = """## Question a
Mention any two characteristics of a good software product.
**Answer:** Reliability and maintainability.

## Question b
What is the Software Crisis?
**Answer:** ANSWER NOT FOUND
"""


def run_job(monkeypatch, tmp_path, job_id="job-abc"):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "check_ollama", lambda url: None)
    monkeypatch.setattr(
        app_module,
        "ocr_pdf",
        lambda job, pdf, doc, *a: [QP] if doc == "question" else ["answers page"],
    )
    monkeypatch.setattr(app_module, "match_questions_and_answers", lambda *a: MAPPING)
    job = app_module.Job()
    app_module.process_job(job, b"q", b"a", "m", "http://x", 100, 100, job_id)
    return job


def events(job):
    return {e["event"]: e["data"] for e in job.events}


def test_job_saves_stages_and_publishes_items(monkeypatch, tmp_path):
    job = run_job(monkeypatch, tmp_path)
    ev = events(job)
    assert "complete" in ev and "job_error" not in ev
    folder = tmp_path / "jobs" / "job-abc"
    assert (folder / "mapping.md").read_text(encoding="utf-8") == MAPPING
    ocr = storage.load_json(folder / "ocr.json")
    assert ocr["answer_pages"] == ["answers page"]
    items = storage.load_json(folder / "items.json")
    assert [i["qid"] for i in items["items"]][:3] == ["A-a", "A-b", "A-c"]
    assert items["items"][0]["answer"] == "Reliability and maintainability."
    assert items["items"][1]["attempted"] is False
    assert items["summary"]["countable_total"] == 30
    exam = storage.load_json(tmp_path / "exams" / ev["items_parsed"]["exam_id"] / "questions.json")
    assert len(exam["questions"]) == 15 and "answer" not in exam["questions"][0]


def test_matched_event_still_published_before_items(monkeypatch, tmp_path):
    job = run_job(monkeypatch, tmp_path)
    names = [e["event"] for e in job.events]
    assert names.index("matched") < names.index("items_parsed") < names.index("complete")


def test_parser_failure_does_not_break_job(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise ValueError("bad")

    monkeypatch.setattr(app_module, "parse_mapping", boom)
    job = run_job(monkeypatch, tmp_path)
    ev = events(job)
    assert "complete" in ev and "items_parsed" not in ev


def test_generate_wraps_llm_errors(monkeypatch):
    def fail(*a, **k):
        raise app_module.llm.LLMError("down")

    monkeypatch.setattr(app_module.llm, "generate_text", fail)
    try:
        app_module.generate("p", "m", "http://x", 5)
    except RuntimeError as exc:
        assert "down" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")

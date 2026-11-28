import pytest

from pipeline import storage


def test_exam_id_ignores_whitespace_and_case():
    a = storage.exam_id_for("PART A\n  1. Define   X")
    b = storage.exam_id_for("part a 1. define x")
    assert a == b and len(a) == 12
    assert a != storage.exam_id_for("part a 1. define y")


def test_save_and_load_roundtrip(tmp_path):
    folder = storage.job_dir("job-1", base=tmp_path)
    assert folder == tmp_path / "jobs" / "job-1" and folder.is_dir()
    storage.save_json(folder / "items.json", {"name": "பெயர்", "n": 1})
    assert storage.load_json(folder / "items.json") == {"name": "பெயர்", "n": 1}
    storage.save_text(folder / "mapping.md", "## Question 1")
    assert (folder / "mapping.md").read_text(encoding="utf-8") == "## Question 1"
    assert not list(folder.glob("*.tmp"))


def test_unsafe_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        storage.job_dir("../escape", base=tmp_path)

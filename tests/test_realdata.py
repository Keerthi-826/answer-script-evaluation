import json

import pytest

from pipeline import realdata as RD


def q(awarded, max_marks=4.0, status="graded", flags=(), justification="why"):
    return {"awarded": awarded, "max_marks": max_marks, "status": status, "flags": list(flags),
            "justification": justification}


def test_teacher_marks_add_up_to_each_final():
    marks = RD.load_teacher()
    for script in ("S06", "S32", "S43", "S42"):
        cells = [v for v in marks[script]["marks"].values() if v is not None]
        assert sum(cells) == marks[script]["final"], script
        assert len(cells) == 10  # five Part A + five Part B cells
        assert all(0 <= v <= 4 for v in cells)


def test_unanswered_part_b_cells_are_blank_for_the_other_side_of_each_or():
    for script, data in RD.load_teacher().items():
        if script.startswith("_"):
            continue
        marks = data["marks"]
        for a, b in (("B-1a", "B-2a"), ("B-3a", "B-4a")):
            assert (marks[a] is None) != (marks[b] is None) or (marks[a] is None and marks[b] is None), (script, a, b)
        assert (marks["B-5"] is None) != (marks["B-6"] is None), script  # exactly one of Q5 / Q6


def test_compare_marks_kinds():
    system = {"A-a": q(2), "A-b": q(0), "A-c": q(0, status="not_attempted"), "B-1a": q(3), "B-2a": q(0, status="not_attempted")}
    teacher = {"A-a": 2, "A-b": 2, "A-c": 2, "B-1a": None, "B-2a": None, "A-d": 1}
    recs = {r["qid"]: r for r in RD.compare_marks(system, teacher)}
    assert recs["A-a"]["kind"] == "both" and recs["A-a"]["error"] == 0
    assert recs["A-b"]["error"] == -2  # the system was harsher
    assert recs["A-c"]["kind"] == "missed" and recs["A-c"]["system"] is None  # marked by the teacher, no answer found
    assert recs["B-1a"]["kind"] == "extra" and recs["B-1a"]["system"] == 3  # graded, the teacher left it blank
    assert recs["A-d"]["kind"] == "missed" and recs["A-d"]["max_marks"] is None
    assert "B-2a" not in recs  # neither side saw an answer


def test_questions_are_listed_in_paper_order():
    system = {k: q(1) for k in ("B-4b", "A-c", "B-1a", "A-a", "B-10a" if False else "B-2a")}
    order = [r["qid"] for r in RD.compare_marks(system, {})]
    assert order == ["A-a", "A-c", "B-1a", "B-2a", "B-4b"]


def test_summary_statistics():
    recs = [
        {"kind": "both", "teacher": 2, "system": 2, "error": 0.0, "max_marks": 2},
        {"kind": "both", "teacher": 4, "system": 3, "error": -1.0, "max_marks": 4},
        {"kind": "both", "teacher": 1, "system": 2, "error": 1.0, "max_marks": 2},
        {"kind": "both", "teacher": 3, "system": 3.5, "error": 0.5, "max_marks": 4},
        {"kind": "missed", "teacher": 2, "system": None, "error": None, "max_marks": 2},
        {"kind": "extra", "teacher": None, "system": 1, "error": None, "max_marks": 2},
    ]
    s = RD.summarise(recs)
    assert s["n"] == 4 and s["mae"] == 0.625 and s["bias"] == 0.125
    assert s["exact"] == 0.25 and s["within_0.5"] == 0.5 and s["within_1"] == 1.0
    assert s["missed"] == 1 and s["extra"] == 1
    assert s["mae_pct_of_max"] == pytest.approx((0 + 25 + 50 + 12.5) / 4, abs=0.05)
    assert -1 <= s["correlation"] <= 1


def test_summary_edge_cases():
    assert RD.summarise([]) == {"n": 0, "missed": 0, "extra": 0}
    same = [{"kind": "both", "teacher": 2, "system": 2, "error": 0.0, "max_marks": 2}] * 4
    assert RD.summarise(same)["correlation"] is None  # no variation: correlation is undefined
    assert RD._pearson([1, 2, 3], [2, 4, 6]) == 1.0 and RD._pearson([1, 2, 3], [3, 2, 1]) == -1.0


def test_build_report_from_saved_evaluations(tmp_path, monkeypatch):
    from pipeline import storage

    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    folder = tmp_path / "real" / "S06"
    folder.mkdir(parents=True)
    questions = [{"qid": k, "awarded": v, "max_marks": 2.0 if k[0] == "A" else 4.0, "status": "graded", "flags": [],
                  "justification": "ok"} for k, v in {"A-a": 2, "A-b": 1, "B-1a": 4, "B-5": 3.5}.items()]
    storage.save_json(folder / "evaluation.json", {"questions": questions, "totals": {"overall": 10.5}, "flags": ["or_mixed"]})
    text, data = RD.build_report(["S06", "S32"])  # S32 has no evaluation yet: skipped
    assert "| S06 | 28 | 10.5 | -17.5 | or_mixed |" in text
    assert data["summary"]["n"] == 4 and data["summary"]["missed"] == 6  # teacher marks the other six cells
    assert "### S32" not in text

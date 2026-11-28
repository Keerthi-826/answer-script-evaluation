import pytest

from pipeline.mapping_parser import QAItem
from pipeline.verification import reconcile as R
from pipeline.verification import verify as V


def q(qid="A-a", awarded=2.0, max_marks=2.0, flags=(), status="graded"):
    return {"qid": qid, "awarded": awarded, "max_marks": max_marks, "flags": list(flags), "status": status}


SEL = {"reasons": ["low_score_on_attempt"], "audit": False}


@pytest.mark.parametrize("p, v, m, status", [
    (2, 2, 2, "agree"), (2, 1.5, 2, "agree"), (3, 2.5, 4, "agree"), (4, 3, 4, "disputed"),
    (2, 1, 2, "disputed"), (8, 7.5, 8, "agree"), (8, 6.5, 8, "disputed"),
    (10, 9.2, 10, "minor"),  # on a big question, under a mark apart is only noted
])
def test_agreement_levels(p, v, m, status):
    assert R.agreement(p, v, m)[1] == status


def test_a_dispute_is_queued_with_both_marks_and_the_grader_mark_stands_by_default():
    r = R.reconcile_question(q(awarded=0.0), SEL, {"awarded": 2.0}, None)
    assert r["agreement"] == "disputed" and r["needs_review"] and r["review_priority"] > 0.5
    assert r["primary_awarded"] == 0.0 and r["verifier_awarded"] == 2.0 and r["final_awarded"] == 0.0
    assert r["reasons"] == ["verifier gives 2, grader gave 0"]


def test_agreement_is_not_queued():
    r = R.reconcile_question(q(awarded=2.0), SEL, {"awarded": 2.0}, None)
    assert not r["needs_review"] and r["review_priority"] == 0.0 and r["agreement"] == "agree"


def test_no_verifier_result_means_not_checked_and_never_queued_on_its_own():
    r = R.reconcile_question(q(flags=["unverified_quote"]), SEL, None, None)
    assert r["agreement"] == "not_checked" and not r["needs_review"] and r["final_awarded"] == 2.0


def test_policies_only_act_on_disputes():
    assert R.apply_policy(0.0, 2.0, "disputed", "flag_only") == 0.0
    assert R.apply_policy(0.0, 2.0, "disputed", "mean") == 1.0
    assert R.apply_policy(0.0, 2.0, "disputed", "higher") == 2.0
    assert R.apply_policy(2.0, 1.5, "agree", "higher") == 2.0   # agreement never changes a mark
    assert R.apply_policy(1.0, 2.5, "disputed", "mean") == 2.0   # 1.75 rounds to the nearest half
    with pytest.raises(ValueError):
        R.apply_policy(1, 2, "disputed", "average")


def test_vision_check_is_queued_when_it_contradicts_the_text_heuristic():
    credited = q("B-5", 4.0, 4.0, flags=["diagram_question", "diagram_credited"])
    r = R.reconcile_question(credited, SEL, {"awarded": 4.0}, {"checked": True, "drawn": False})
    assert r["needs_review"] and "shows none" in r["reasons"][0] and r["agreement"] == "agree"
    missed = q("B-5", 1.0, 4.0, flags=["diagram_question"])
    r = R.reconcile_question(missed, SEL, {"awarded": 1.0}, {"checked": True, "drawn": True})
    assert r["needs_review"] and "not credited" in r["reasons"][0]
    ok = R.reconcile_question(credited, SEL, {"awarded": 4.0}, {"checked": True, "drawn": True})
    assert not ok["needs_review"]
    assert R.vision_mismatch(credited, {"checked": False}) is None and R.vision_mismatch(credited, None) is None


def test_script_summary_confidence_audit_rate_and_queue_order():
    rs = [R.reconcile_question(q("A-a", 0.0, 2.0), SEL, {"awarded": 2.0}, None),
          R.reconcile_question(q("B-1", 0.0, 4.0), SEL, {"awarded": 4.0}, None),
          R.reconcile_question(q("A-b", 2.0, 2.0), {"reasons": ["audit_sample"], "audit": True}, {"awarded": 2.0}, None),
          R.reconcile_question(q("A-c", 2.0, 2.0), SEL, None, None)]
    s = R.script_summary(rs)
    assert s["checked"] == 3 and s["selected"] == 4 and s["disputed"] == 2
    assert s["confidence"] == round(2 / 8, 3) and s["audit_error_rate"] == 0.0
    assert s["review_queue"] == ["B-1", "A-a"]  # the larger disagreement first
    assert R.script_summary([]) == {"checked": 0, "selected": 0, "disputed": 0, "confidence": None,
                                    "audit_error_rate": None, "review_queue": []}


def _items():
    def mk(qid, main, part, marks, group=None):
        return QAItem(qid=qid, part=part, number=main, question="q", answer="a", max_marks=marks, main=main,
                      or_group=group)
    return [mk("A-a", "A-a", "A", 2), mk("B-1a", "B-1", "B", 4, "g1"), mk("B-2a", "B-2", "B", 4, "g1")]


def _evaluation():
    return {"job_id": "j", "exam_id": "e", "questions": [
        q("A-a", 0.0, 2.0), q("B-1a", 2.0, 4.0), q("B-2a", 0.0, 4.0, status="not_attempted")]}


def test_teacher_decision_overrides_everything_and_totals_are_recomputed(tmp_path):
    ev = _evaluation()
    ver = V.build_verification(ev, [{"qid": "A-a", "reasons": ["low_score_on_attempt"], "audit": False}],
                               {"A-a": {"awarded": 2.0}}, {}, policy="mean")
    eff = V.effective_evaluation(ev, ver, {}, _items())
    first = {x["qid"]: x for x in eff["questions"]}["A-a"]
    assert first["awarded"] == 1.0 and first["mark_source"] == "verifier_policy" and first["grader_awarded"] == 0.0
    V.save_decision(tmp_path, "A-a", 2.0, 2.0, "answer is correct")
    eff = V.effective_evaluation(ev, ver, V.load_decisions(tmp_path), _items())
    assert {x["qid"]: x for x in eff["questions"]}["A-a"]["mark_source"] == "teacher"
    assert eff["totals"]["overall"] == 4.0  # 2 for A-a, plus the answered side of the OR
    assert ev["questions"][0]["awarded"] == 0.0  # the grader's evaluation is untouched


def test_decisions_are_validated(tmp_path):
    with pytest.raises(ValueError):
        V.save_decision(tmp_path, "A-a", 3.0, 2.0)
    with pytest.raises(ValueError):
        V.save_decision(tmp_path, "A-a", 1.3, 2.0)
    assert V.load_decisions(tmp_path) == {}

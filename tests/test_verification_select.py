from pipeline.verification import select as V
from pipeline.verification.pages import pages_for_answer


def q(qid, awarded, max_marks=4.0, status="graded", flags=()):
    return {"qid": qid, "awarded": awarded, "max_marks": max_marks, "status": status, "flags": list(flags)}


def test_low_mark_on_an_attempted_answer_is_selected():
    got = V.select_questions([q("A-a", 0.0, 2.0), q("A-b", 1.0, 2.0), q("A-c", 2.0, 2.0)], audit_share=0)
    assert [(c["qid"], c["reasons"]) for c in got] == [("A-a", ["low_score_on_attempt"])]  # 1.0 of 2 is exactly half: fine


def test_grader_flags_and_visual_flags_are_reasons():
    got = V.select_questions([q("B-1", 4.0, flags=["unverified_quote", "diagram_question", "or_mixed"])], audit_share=0)
    assert got[0]["reasons"] == ["flag:or_mixed", "flag:unverified_quote", "visual:diagram_question"]


def test_unattempted_questions_are_never_selected_even_when_audited():
    qs = [q("A-a", 0.0, 2.0, status="not_attempted"), q("A-b", 2.0, 2.0, status="not_attempted")]
    assert V.select_questions(qs, audit_share=1.0) == []


def test_audit_sample_is_seeded_and_only_draws_from_unflagged_questions():
    qs = [q(f"A-{i}", 4.0) for i in range(10)] + [q("B-1", 0.0)]
    first = V.select_questions(qs, audit_share=0.2, seed=3)
    assert first == V.select_questions(qs, audit_share=0.2, seed=3)
    audits = [c for c in first if c["audit"]]
    assert len(audits) == 2 and all(c["reasons"] == ["audit_sample"] for c in audits)
    assert any(c["qid"] == "B-1" and not c["audit"] for c in first)
    assert [c["qid"] for c in first] == sorted([c["qid"] for c in first], key=lambda x: [z["qid"] for z in qs].index(x))


def test_pages_for_answer_finds_the_page_the_text_was_written_on():
    pages = ["Software crisis refers to failed projects that overran time and cost and quality.",
             "A functional requirement states what the system should do, for example an ATM dispenses cash after pin entry.",
             "Spiral model has risk analysis loops and each loop has planning engineering and evaluation phases."]
    assert pages_for_answer("A functional requirement states what the system should do, for example an ATM dispenses cash", pages) == [2]
    assert pages_for_answer("", pages) == [] and pages_for_answer("something else entirely unrelated words here", pages) == []


def test_everything_selects_every_graded_question_but_not_unattempted_ones():
    qs = [q("A-a", 2.0, 2.0), q("A-b", 0.0, 2.0, flags=["unverified_quote"]), q("A-c", 0.0, 2.0, status="not_attempted")]
    got = V.select_questions(qs, everything=True)
    assert [(c["qid"], c["reasons"], c["audit"]) for c in got] == [
        ("A-a", ["full_check"], False), ("A-b", ["low_score_on_attempt", "flag:unverified_quote"], False)]

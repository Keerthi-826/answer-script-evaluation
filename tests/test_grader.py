from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import llm
from pipeline.evaluation import evaluate as E
from pipeline.evaluation import grader as G
from pipeline.evaluation.rubric import Criterion, Rubric, build_rubrics
from pipeline.mapping_parser import QAItem, parse_question_paper

FIX = Path(__file__).parent / "fixtures"
QP = (FIX / "QP.txt").read_text(encoding="utf-8")
KEY = (FIX / "Key.txt").read_text(encoding="utf-8")


def make_item(qid="A-a", question="Mention any two characteristics of a good software product.",
              answer="Reliability: it works correctly. Maintainability: easy to modify.", marks=2.0, **kw):
    return QAItem(qid=qid, part=qid[0], number=qid[2:], question=question, answer=answer,
                  max_marks=marks, main=qid, match_score=kw.pop("match_score", 100.0), **kw)


def make_rubric(source="key"):
    return Rubric(qid="A-a", part="A", question="q", max_marks=2.0, source=source, criteria=[
        Criterion(id="c1", kind="any_n", point="Names two characteristics", n=2, marks_each=1.0, marks=2.0,
                  accepted=["Reliability", "Maintainability"], alternatives_allowed=True)])


GOOD_GRADE = {"criteria": [{"id": "c1", "verdict": "full", "quote": "", "items": [
    {"name": "Reliability", "quote": "it works correctly", "source_ids": []},
    {"name": "Maintainability", "quote": "easy to modify", "source_ids": []}]}], "justification": "Both given."}


class FakeKB:
    def __init__(self, hits):
        self.hits, self.queries = hits, []

    def search(self, query, k=5, **kw):
        self.queries.append((query, kw))
        return self.hits


def hit(i, text="Dependability is an essential attribute."):
    return SimpleNamespace(chunk=SimpleNamespace(id=i, text=text, source=f"Book, {i}"), cosine=0.7)


def fake_llm(response):
    seen = []

    def call(prompt, schema):
        seen.append(prompt)
        if isinstance(response, Exception):
            raise response
        return response

    call.seen = seen
    return call


# ---------------------------------------------------------------- skip rules


def test_empty_answer_is_not_attempted_and_the_model_is_not_called():
    call = fake_llm(GOOD_GRADE)
    r = G.grade_item(make_item(answer=""), make_rubric(), kb=None, llm_call=call)
    assert r["status"] == "not_attempted" and r["awarded"] == 0 and call.seen == []


def test_missing_or_empty_rubric_cannot_be_graded():
    call = fake_llm(GOOD_GRADE)
    assert G.grade_item(make_item(), None, kb=None, llm_call=call)["status"] == "no_rubric"
    empty = Rubric(qid="A-a", part="A", question="q", max_marks=2, source="none")
    r = G.grade_item(make_item(), empty, kb=None, llm_call=call)
    assert r["status"] == "no_rubric" and "no_rubric" in r["flags"] and call.seen == []


def test_model_failure_is_reported_not_hidden():
    r = G.grade_item(make_item(), make_rubric(), kb=None, llm_call=fake_llm(llm.LLMError("boom")))
    assert r["status"] == "grading_failed" and "grading_failed" in r["flags"] and r["awarded"] == 0


# ---------------------------------------------------------------- grading


def test_a_full_grade_flows_through_verification():
    r = G.grade_item(make_item(), make_rubric(), kb=None, llm_call=fake_llm(GOOD_GRADE), model="m")
    assert r["status"] == "graded" and r["awarded"] == 2.0 and r["flags"] == []
    assert r["justification"] == "Both given." and r["model"] == "m" and r["prompt_version"] == G.PROMPT_VERSION
    assert [i["name"] for i in r["criteria"][0]["items"]] == ["Reliability", "Maintainability"]


def test_prompt_contains_rubric_evidence_and_answer():
    call = fake_llm(GOOD_GRADE)
    kb = FakeKB([hit("som9:ch1:1.1:p8:c1")])
    G.grade_item(make_item(), make_rubric(), kb=kb, llm_call=call)
    p = call.seen[0]
    assert "QUESTION (2 marks): Mention any two" in p
    assert "c1 [any_n: the student needs 2 of the listed items, 1 mark each]" in p
    assert "Listed items: Reliability; Maintainability" in p and "Other reasonable, correct items also count" in p
    assert "[som9:ch1:1.1:p8:c1] Dependability is an essential attribute." in p
    assert "<<<\nReliability: it works correctly." in p and "STRUCTURAL CHECK" not in p
    query, kw = kb.queries[0]
    assert query.startswith("Mention any two characteristics") and "Reliability: it works" in query
    assert kw["budget_tokens"] == G.EVIDENCE_TOKENS


def test_alternative_credit_through_the_whole_path():
    answer = "Dependability and efficiency are good characteristics."
    grade = {"criteria": [{"id": "c1", "verdict": "full", "quote": "", "items": [
        {"name": "Dependability", "quote": "Dependability and efficiency", "source_ids": ["som9:ch1:1.1:p8:c1"]},
        {"name": "Efficiency", "quote": "efficiency are good", "source_ids": ["som9:ch1:1.1:p8:c1"]}]}],
        "justification": "Both supported."}
    r = G.grade_item(make_item(answer=answer), make_rubric(), kb=FakeKB([hit("som9:ch1:1.1:p8:c1")]),
                     llm_call=fake_llm(grade))
    assert r["awarded"] == 2.0 and "alternative_credit" in r["flags"]
    assert r["evidence"] == ["som9:ch1:1.1:p8:c1"] and r["evidence_sources"] == ["Book, som9:ch1:1.1:p8:c1"]


def test_alternative_with_a_fabricated_source_is_treated_as_unsourced():
    grade = {"criteria": [{"id": "c1", "verdict": "full", "quote": "", "items": [
        {"name": "Dependability", "quote": "Dependability", "source_ids": ["made:up"]}]}], "justification": ""}
    r = G.grade_item(make_item(answer="Dependability is good."), make_rubric(), kb=FakeKB([hit("real:id")]),
                     llm_call=fake_llm(grade))
    assert "unsourced_alternative" in r["flags"] and "alternative_credit" not in r["flags"]  # the made-up id earns no source credit
    assert r["criteria"][0]["items"][0]["source_ids"] == []


# ---------------------------------------------------------------- flags


@pytest.mark.parametrize("answer, flag", [
    ("[UNCLEAR] [UNCLEAR] works [UNCLEAR] and easy", "ocr_uncertain"),
    ("works fine [OCR FAILED]", "ocr_uncertain"),
    ("word " * (G.MAX_ANSWER_WORDS + 5), "long_answer_truncated"),
])
def test_answer_based_flags(answer, flag):
    r = G.grade_item(make_item(answer=answer), make_rubric(), kb=None, llm_call=fake_llm(GOOD_GRADE))
    assert flag in r["flags"]


def test_long_answers_are_cut_for_the_model_but_verified_against_the_full_text():
    tail_quote = "easy to modify in the last line"
    answer = ("padding " * G.MAX_ANSWER_WORDS) + tail_quote
    call = fake_llm({"criteria": [{"id": "c1", "verdict": "full", "quote": "", "items": [
        {"name": "Maintainability", "quote": tail_quote, "source_ids": []}]}], "justification": ""})
    r = G.grade_item(make_item(answer=answer), make_rubric(), kb=None, llm_call=call)
    assert tail_quote not in call.seen[0] and r["awarded"] == 1.0  # found in the full answer


def test_mapping_and_diagram_flags():
    r = G.grade_item(make_item(match_score=45.0), make_rubric(), kb=None, llm_call=fake_llm(GOOD_GRADE))
    assert "mapping_uncertain" in r["flags"]
    q = make_item(qid="B-6", question="Draw a UML Class Diagram for a shop.", marks=2.0)
    r = G.grade_item(q, make_rubric(), kb=None, llm_call=fake_llm(GOOD_GRADE))
    assert "diagram_question" in r["flags"] and "mapping_uncertain" not in r["flags"]


def test_low_evidence_is_only_raised_for_rubrics_not_built_from_the_key():
    for source, expected in (("key", False), ("textbook", True)):
        r = G.grade_item(make_item(), make_rubric(source), kb=FakeKB([]), llm_call=fake_llm(GOOD_GRADE))
        assert ("low_evidence" in r["flags"]) is expected


def test_decision_table_gets_a_structural_check():
    rubric = Rubric(qid="B-3b", part="B", question="q", max_marks=4, source="key", criteria=[
        Criterion(id="c1", kind="all", point="Builds the table", marks=4, marks_each=4)])
    question = "Construct a decision table for an online library book issue system."
    table = "Valid member? Y Y N N\nNo overdue? Y N Y N\nIssue X - - -\nReject - X X X"
    call = fake_llm({"criteria": [{"id": "c1", "verdict": "full", "quote": "Valid member? Y Y N N"}], "justification": "ok"})
    r = G.grade_item(make_item("B-3b", question, table, 4.0), rubric, kb=None, llm_call=call)
    assert "STRUCTURAL CHECK" in call.seen[0] and "so it is complete" in call.seen[0]
    assert r["awarded"] == 4.0 and "decision_table_incomplete" not in r["flags"] and "diagram_question" in r["flags"]
    bad = "Valid member? Y Y N\nNo overdue? Y N Y\nIssue X - -"
    r = G.grade_item(make_item("B-3b", question, bad, 4.0), rubric, kb=None, llm_call=call)
    assert "decision_table_incomplete" in r["flags"] and r["structural_check"]["missing_combinations"] == 1


# ---------------------------------------------------------------- whole script


def test_evaluate_script_totals_or_and_resume(tmp_path):
    items = parse_question_paper(QP)
    payload = build_rubrics("exam", items, KEY, llm_call=None, base=tmp_path)
    by = {i.qid: i for i in items}
    by["A-b"].answer = "The software crisis means large projects ran late and over budget."
    by["B-1a"].answer = "Communication, planning, modeling, construction and deployment are the activities."
    by["B-2a"].answer = "The spiral model is risk driven."

    def judge(prompt, schema):
        if "LISTED ITEMS" in prompt:  # the narrow second-pass item check finds nothing here
            return {"items": []}
        # Pretend the model gives full credit with a quote that really is in the answer.
        ans = prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
        quote = " ".join(ans.split()[:3])
        ids = [line.split(" ", 1)[0] for line in prompt.split("RUBRIC:\n", 1)[1].split("\n\nTEXTBOOK", 1)[0].splitlines()
               if line[:1] == "c"]
        return {"criteria": [{"id": i, "verdict": "full", "quote": quote, "items": []} for i in ids], "justification": "ok"}

    calls = []
    count = lambda p, s: ("RUBRIC:" in p and calls.append(1)) or judge(p, s)
    ev = E.evaluate_script(items, payload, llm_call=count, model="m", exam_id="exam")
    assert len(calls) == 3  # only the three answered questions get a full grading call
    q = {r["qid"]: r for r in ev["questions"]}
    assert q["A-b"]["awarded"] == 2.0 and q["A-a"]["status"] == "not_attempted"
    assert ev["or_choices"]["B-UNIT-I"]["both_answered"] is True
    assert ev["totals"]["B"] == max(q["B-1a"]["awarded"], q["B-2a"]["awarded"])
    assert q["B-1a"]["counted"] != q["B-2a"]["counted"]
    assert ev["totals"]["max"] == 30 and "or_mixed" in ev["flags"]

    again = E.evaluate_script(items, payload, llm_call=count, resume=ev["questions"])
    assert len(calls) == 3 and again["totals"] == ev["totals"]  # resumed: nothing re-graded


# ---------------------------------------------------------------- second-pass item check, structural caps


def two_pass(first, second):
    """A fake model: `first` answers the full grading prompt, `second` the narrow item check."""
    seen = []

    def call(prompt, schema):
        seen.append("second" if "LISTED ITEMS" in prompt else "first")
        return second if "LISTED ITEMS" in prompt else first

    call.seen = seen
    return call


def test_second_pass_rescues_a_list_criterion_the_model_left_empty():
    # Real failure: the model praised the answer in its justification but listed no items.
    first = {"criteria": [{"id": "c1", "verdict": "none", "quote": "", "items": []}], "justification": "Both correct."}
    second = {"items": [{"name": "Reliability", "quote": "it works correctly", "source_ids": []},
                        {"name": "Maintainability", "quote": "easy to modify", "source_ids": []}]}
    call = two_pass(first, second)
    r = G.grade_item(make_item(), make_rubric(), kb=None, llm_call=call)
    assert call.seen == ["first", "second"] and r["awarded"] == 2.0 and "items_rechecked" in r["flags"]


def test_second_pass_cannot_invent_items_and_is_skipped_when_items_were_found():
    first = {"criteria": [{"id": "c1", "verdict": "none", "quote": "", "items": []}], "justification": ""}
    second = {"items": [{"name": "Reliability", "quote": "never written by the student", "source_ids": []}]}
    wrong = G.grade_item(make_item(answer="Efficiency only."), make_rubric(), kb=None, llm_call=two_pass(first, second))
    assert wrong["awarded"] == 0.0  # the claimed item is not in the answer
    call = two_pass(GOOD_GRADE, {"items": []})
    G.grade_item(make_item(), make_rubric(), kb=None, llm_call=call)
    assert call.seen == ["first"]  # items were found, no second call


def test_second_pass_failure_does_not_break_grading():
    state = {"n": 0}

    def call(prompt, schema):
        state["n"] += 1
        if "LISTED ITEMS" in prompt:
            raise llm.LLMError("timeout")
        return {"criteria": [{"id": "c1", "verdict": "none", "quote": "", "items": []}], "justification": ""}

    r = G.grade_item(make_item(), make_rubric(), kb=None, llm_call=call)
    assert r["status"] == "graded" and r["awarded"] == 0.0 and state["n"] == 2


def test_incomplete_decision_table_cannot_earn_full_marks_on_table_criteria():
    rubric = Rubric(qid="B-3b", part="B", question="q", max_marks=4, source="key", criteria=[
        Criterion(id="c1", kind="all", point="Defines the two conditions", marks=1, marks_each=1),
        Criterion(id="c2", kind="all", point="Constructs a decision table in a clear format", marks=1.5, marks_each=1.5),
        Criterion(id="c3", kind="all", point="Lists the rules for every combination", marks=1.5, marks_each=1.5)])
    question = "Construct a decision table for an online library book issue system."
    answer = "Valid member? Y Y N\nNo overdue? Y N Y\nIssue X - -"
    grade = {"criteria": [{"id": i, "verdict": "full", "quote": "Valid member? Y Y N"} for i in ("c1", "c2", "c3")],
             "justification": "ok"}
    r = G.grade_item(make_item("B-3b", question, answer, 4.0), rubric, kb=None, llm_call=fake_llm(grade))
    verdicts = {c["id"]: c["verdict"] for c in r["criteria"]}
    assert verdicts == {"c1": "full", "c2": "partial", "c3": "partial"} and r["awarded"] == 3.5  # 1 + 1.125 + 1.125 = 3.25 -> 3.5
    assert {"decision_table_incomplete", "capped_by_structure"} <= set(r["flags"])
    full_table = "Valid member? Y Y N N\nNo overdue? Y N Y N\nIssue X - - -"
    r = G.grade_item(make_item("B-3b", question, full_table, 4.0), rubric, kb=None, llm_call=fake_llm(grade))
    assert r["awarded"] == 4.0 and "capped_by_structure" not in r["flags"]

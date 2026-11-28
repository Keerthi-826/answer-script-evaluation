from types import SimpleNamespace

import pytest

from pipeline.evaluation import scoring as S
from pipeline.evaluation.rubric import Criterion, Rubric

ANSWER = ("Reliability means the software performs correctly and consistently. "
          "It should also be easy to maintain and modify. Efficiency matters too.")


def rubric(*criteria, max_marks=2.0):
    return Rubric(qid="Q", part="A", question="q", max_marks=max_marks, source="key", criteria=list(criteria))


def all_c(id="c1", marks=2.0):
    return Criterion(id=id, kind="all", point="p", marks=marks, marks_each=marks)


def any_c(id="c1", n=2, each=1.0, accepted=("Reliability", "Maintainability"), alt=False):
    return Criterion(id=id, kind="any_n", point="p", n=n, marks_each=each, marks=n * each,
                     accepted=list(accepted), alternatives_allowed=alt)


def grade(**kw):
    return {"criteria": kw.get("criteria", []), "extra_credit": kw.get("extra", [])}


# ---------------------------------------------------------------- helpers


def test_round_half_and_norm():
    assert [S.round_half(x) for x in (0.2, 0.25, 0.74, 0.75, 1.3, 3.9)] == [0.0, 0.5, 0.5, 1.0, 1.5, 4.0]
    assert S.norm("Hello,  World-Wide!") == "hello world wide"


def test_quote_found_exact_fuzzy_and_missing():
    assert S.quote_found("performs correctly and consistently", ANSWER)
    assert S.quote_found("performs corectly and consistantly", ANSWER)  # OCR-level slips
    assert not S.quote_found("encryption protects data in transit", ANSWER)
    assert not S.quote_found("", ANSWER) and not S.quote_found("ab", ANSWER)


def test_match_accepted():
    accepted = ["Technical Feasibility", "Economic Feasibility"]
    assert S.match_accepted("technical", accepted) == "Technical Feasibility"
    assert S.match_accepted("Economic feasibilty", accepted) == "Economic Feasibility"
    assert S.match_accepted("Legal", accepted) is None


# ---------------------------------------------------------------- "all" criteria


@pytest.mark.parametrize("verdict, factor", [("full", 1.0), ("partial", S.PARTIAL_FACTOR), ("none", 0.0)])
def test_all_criterion_verdicts(verdict, factor):
    g = grade(criteria=[{"id": "c1", "verdict": verdict, "quote": "performs correctly and consistently"}])
    r = S.score_question(rubric(all_c()), ANSWER, g, set())
    assert r["awarded"] == 2 * factor and r["criteria"][0]["verdict"] == verdict and r["flags"] == []


def test_a_quote_that_is_not_in_the_answer_downgrades_one_level():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "the system uses blockchain ledgers"}])
    r = S.score_question(rubric(all_c()), ANSWER, g, set())
    assert r["criteria"][0]["verdict"] == "partial" and r["awarded"] == 2 * S.PARTIAL_FACTOR and "unverified_quote" in r["flags"]
    g = grade(criteria=[{"id": "c1", "verdict": "partial", "quote": "invented text about gophers"}])
    assert S.score_question(rubric(all_c()), ANSWER, g, set())["awarded"] == 0.0


def test_credit_with_no_quote_at_all_is_not_trusted():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": ""}])
    r = S.score_question(rubric(all_c()), ANSWER, g, set())
    assert r["awarded"] == 2 * S.PARTIAL_FACTOR and "unverified_quote" in r["flags"]


def test_missing_or_invalid_criteria_score_zero():
    r = S.score_question(rubric(all_c()), ANSWER, grade(criteria=[{"id": "zzz", "verdict": "full", "quote": "x"}]), set())
    assert r["awarded"] == 0.0 and r["criteria"][0]["verdict"] == "none"
    r = S.score_question(rubric(all_c()), ANSWER, grade(criteria=[{"id": "c1", "verdict": "excellent", "quote": "x"}]), set())
    assert r["awarded"] == 0.0


def test_all_criterion_credit_backed_by_the_textbook_raises_the_alternative_flag():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "performs correctly", "source_ids": ["b:1", "fake"]}])
    r = S.score_question(rubric(all_c()), ANSWER, g, {"b:1"})
    assert r["criteria"][0]["source_ids"] == ["b:1"] and "alternative_credit" in r["flags"]


# ---------------------------------------------------------------- "any_n" criteria


def item(name, quote="", sids=()):
    return {"name": name, "quote": quote, "source_ids": list(sids)}


def test_any_n_counts_listed_items_found_in_the_answer():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "", "items": [
        item("Reliability", "performs correctly and consistently"), item("Maintainability", "easy to maintain and modify")]}])
    r = S.score_question(rubric(any_c()), ANSWER, g, set())
    c = r["criteria"][0]
    assert r["awarded"] == 2.0 and c["verdict"] == "full" and [i["name"] for i in c["items"]] == ["Reliability", "Maintainability"]


def test_any_n_partial_and_cap_at_n():
    one = grade(criteria=[{"id": "c1", "verdict": "partial", "quote": "", "items": [item("Reliability", "performs correctly")]}])
    r = S.score_question(rubric(any_c()), ANSWER, one, set())
    assert r["awarded"] == 1.0 and r["criteria"][0]["verdict"] == "partial"
    many = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "", "items": [
        item("Reliability", "performs correctly"), item("Maintainability", "easy to maintain")]}])
    assert S.score_question(rubric(any_c(n=1, each=2.0)), ANSWER, many, set())["awarded"] == 2.0  # capped at n=1


def test_same_item_named_twice_counts_once():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "", "items": [
        item("Reliability", "performs correctly"), item("reliable", "performs correctly and consistently")]}])
    assert S.score_question(rubric(any_c()), ANSWER, g, set())["awarded"] == 1.0


def test_item_not_in_the_answer_is_rejected_and_flagged():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "", "items": [
        item("Reliability", "performs correctly"), item("Maintainability", "it can be refactored easily")]}])
    r = S.score_question(rubric(any_c(accepted=("Reliability", "Maintainability"))), ANSWER[:70], g, set())
    c = r["criteria"][0]
    assert r["awarded"] == 1.0 and "unverified_quote" in r["flags"]
    assert c["rejected_items"] == [{"name": "Maintainability", "reason": "not found in the student's answer"}]


def test_unlisted_item_needs_alternatives_allowed_and_real_evidence():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "", "items": [
        item("Efficiency", "Efficiency matters too", ["b:1"])]}])
    strict = S.score_question(rubric(any_c(n=1, each=2.0, alt=False)), ANSWER, g, {"b:1"})
    assert strict["awarded"] == 0.0 and strict["criteria"][0]["rejected_items"]
    no_evidence = S.score_question(rubric(any_c(n=1, each=2.0, alt=True)), ANSWER, g, set())
    # the cited id was never retrieved: a reasonable item with no passage behind it earns half, and is flagged
    assert no_evidence["awarded"] == 2.0 * S.UNSOURCED_ITEM_FACTOR and "unsourced_alternative" in no_evidence["flags"]
    assert no_evidence["criteria"][0]["items"][0]["origin"] == "unsourced"
    ok = S.score_question(rubric(any_c(n=1, each=2.0, alt=True)), ANSWER, g, {"b:1"})
    assert ok["awarded"] == 2.0 and "alternative_credit" in ok["flags"]
    assert ok["criteria"][0]["items"][0]["origin"] == "alternative" and ok["criteria"][0]["items"][0]["source_ids"] == ["b:1"]


# ---------------------------------------------------------------- extra credit and rounding


def test_extra_credit_needs_evidence_and_quote_and_is_capped_by_unmet_marks():
    base = [{"id": "c1", "verdict": "partial", "quote": "performs correctly and consistently"}]
    extra = [{"point": "Mentions efficiency", "quote": "Efficiency matters too", "source_ids": ["b:1"]},
             {"point": "Invented", "quote": "quantum", "source_ids": ["b:1"]},
             {"point": "No evidence", "quote": "Efficiency matters too", "source_ids": ["x"]}]
    r = S.score_question(rubric(all_c(marks=4.0), max_marks=4.0), ANSWER, grade(criteria=base, extra=extra), {"b:1"})
    assert r["extra_marks"] == 0.5 and r["awarded"] == S.round_half(4 * S.PARTIAL_FACTOR + 0.5) and len(r["extra_credit"]) == 1 and "alternative_credit" in r["flags"]
    full = [{"id": "c1", "verdict": "full", "quote": "performs correctly and consistently"}]
    r = S.score_question(rubric(all_c(marks=2.0)), ANSWER, grade(criteria=full, extra=extra[:1]), {"b:1"})
    assert r["awarded"] == 2.0 and r["extra_marks"] == 0.0 and r["extra_credit"] == []  # nothing left to earn


def test_total_is_rounded_to_half_marks_and_never_exceeds_the_maximum():
    cs = [all_c(id=f"c{i}", marks=1.3333) for i in range(3)]
    g = grade(criteria=[{"id": f"c{i}", "verdict": "partial", "quote": "performs correctly"} for i in range(3)])
    r = S.score_question(rubric(*cs, max_marks=4.0), ANSWER, g, set())
    assert r["raw_marks"] == pytest.approx(4 * S.PARTIAL_FACTOR, abs=0.01) and r["awarded"] == S.round_half(4 * S.PARTIAL_FACTOR)
    g = grade(criteria=[{"id": f"c{i}", "verdict": "full", "quote": "performs correctly"} for i in range(3)])
    assert S.score_question(rubric(*cs, max_marks=4.0), ANSWER, g, set())["awarded"] == 4.0


# ---------------------------------------------------------------- totals and the OR rule

def q(qid, part, main, group, marks):
    return SimpleNamespace(qid=qid, part=part, main=main, or_group=group, max_marks=marks)


def r(qid, awarded, status="graded"):
    return {"qid": qid, "awarded": awarded, "status": status}


ITEMS = [q("A-a", "A", "A-a", None, 2), q("A-b", "A", "A-b", None, 2),
         q("B-1a", "B", "B-1", "B-UNIT-I", 4), q("B-1b", "B", "B-1", "B-UNIT-I", 4),
         q("B-2a", "B", "B-2", "B-UNIT-I", 4), q("B-2b", "B", "B-2", "B-UNIT-I", 4),
         q("B-5", "B", "B-5", "B-UNIT-III", 4), q("B-6", "B", "B-6", "B-UNIT-III", 4)]


def test_one_side_answered_counts_that_side():
    res = [r("A-a", 2), r("A-b", 1), r("B-1a", 3), r("B-1b", 2.5), r("B-2a", 0, "not_attempted"), r("B-2b", 0, "not_attempted"),
           r("B-5", 0, "not_attempted"), r("B-6", 3.5)]
    t = S.compute_totals(res, ITEMS)
    assert t["totals"] == {"A": 3.0, "B": 9.0, "overall": 12.0, "max": 16.0}
    assert t["or_choices"]["B-UNIT-I"]["counted"] == "B-1" and not t["or_choices"]["B-UNIT-I"]["both_answered"]
    assert t["or_choices"]["B-UNIT-III"]["counted"] == "B-6"
    assert "B-2a" not in t["counted_qids"] and "B-1a" in t["counted_qids"] and t["flags"] == []


def test_higher_side_counts_when_both_are_answered():
    res = [r("A-a", 0, "not_attempted"), r("A-b", 0, "not_attempted"),
           r("B-1a", 1), r("B-1b", 1), r("B-2a", 3), r("B-2b", 3.5),
           r("B-5", 0, "not_attempted"), r("B-6", 0, "not_attempted")]
    t = S.compute_totals(res, ITEMS)
    assert t["or_choices"]["B-UNIT-I"] == {"counted": "B-2", "totals": {"B-1": 2.0, "B-2": 6.5}, "both_answered": True}
    assert t["totals"]["B"] == 6.5 and set(t["counted_qids"]) >= {"B-2a", "B-2b"} and "B-1a" not in t["counted_qids"]
    assert "or_mixed" not in t["flags"]


def test_mixing_parts_from_both_sides_is_flagged():
    res = [r("A-a", 2), r("A-b", 2), r("B-1a", 3), r("B-1b", 0, "not_attempted"),
           r("B-2a", 0, "not_attempted"), r("B-2b", 2.5), r("B-5", 4), r("B-6", 0, "not_attempted")]
    t = S.compute_totals(res, ITEMS)
    assert "or_mixed" in t["flags"] and t["or_choices"]["B-UNIT-I"]["counted"] == "B-1"  # 3.0 beats 2.5


def test_tie_goes_to_the_first_side_and_nothing_answered_counts_zero():
    res = [r("B-1a", 2), r("B-1b", 2), r("B-2a", 2), r("B-2b", 2)]
    assert S.compute_totals(res, ITEMS)["or_choices"]["B-UNIT-I"]["counted"] == "B-1"
    empty = S.compute_totals([], ITEMS)
    assert empty["totals"]["overall"] == 0 and empty["totals"]["max"] == 2 + 2 + 8 + 4


def test_boundary_flag_near_a_pass_mark():
    res = [r("A-a", 2), r("A-b", 2)]
    assert "boundary" in S.compute_totals(res, ITEMS, boundary_marks=(4.5,))["flags"]
    assert "boundary" not in S.compute_totals(res, ITEMS, boundary_marks=(12.0,))["flags"]


def test_items_are_recovered_when_the_model_quotes_them_but_does_not_list_them():
    # Real model output for a correct answer: verdict "full", the items pasted into "quote", no "items".
    answer = "1. Maintainability - easy to modify.\n2. Reliability - performs correctly and consistently."
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": answer}])
    r = S.score_question(rubric(any_c()), answer, g, set())
    assert r["awarded"] == 2.0 and "items_recovered" in r["flags"]
    assert sorted(i["name"] for i in r["criteria"][0]["items"]) == ["Maintainability", "Reliability"]


def test_recovery_still_requires_the_items_to_be_in_the_answer_and_a_credit_verdict():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "Reliability and Maintainability"}])
    assert S.score_question(rubric(any_c()), "Efficiency only.", g, set())["awarded"] == 0.0  # not in the answer
    g = grade(criteria=[{"id": "c1", "verdict": "none", "quote": "Reliability and Maintainability"}])
    assert S.score_question(rubric(any_c()), ANSWER, g, set())["awarded"] == 0.0  # model gave no credit


def test_a_quote_stitched_from_separate_sentences_is_checked_piece_by_piece():
    answer = ("The framework gives a common structure for developing software. "
              "It has five activities that every project follows. "
              "These can be adapted to different process models.")
    stitched = "gives a common structure for developing software. These can be adapted to different process models."
    assert S.quote_found(stitched, answer)
    half_invented = "gives a common structure for developing software. Blockchain consensus replaces all testing phases."
    assert not S.quote_found(half_invented, answer)
    assert not S.quote_found("One short line. Another invented line here.", answer)
    assert S.quote_found("performs correctly\nand consistently", ANSWER)


def test_structural_cap_limits_a_full_verdict_to_partial():
    g = grade(criteria=[{"id": "c1", "verdict": "full", "quote": "performs correctly and consistently"}])
    r = S.score_question(rubric(all_c()), ANSWER, g, set(), caps={"c1": "partial"})
    assert r["awarded"] == 2 * S.PARTIAL_FACTOR and "capped_by_structure" in r["flags"]
    r = S.score_question(rubric(all_c()), ANSWER, g, set(), caps={})
    assert r["awarded"] == 2.0


# ---------------------------------------------------------------- full-credit scale and drawn diagrams

def test_an_answer_covering_enough_of_the_rubric_earns_full_marks(monkeypatch):
    monkeypatch.setattr(S, "FULL_CREDIT_AT", 0.6)
    cs = [all_c(id=f"c{i}", marks=1.0) for i in range(4)]  # 4 marks, 4 criteria
    def marks(verdicts):
        g = grade(criteria=[{"id": f"c{i}", "verdict": v, "quote": "performs correctly"} for i, v in enumerate(verdicts)])
        return S.score_question(rubric(*cs, max_marks=4.0), ANSWER, g, set())["awarded"]
    assert marks(["full", "full", "full", "none"]) == 4.0   # 75% covered: full marks
    assert marks(["full", "full", "none", "none"]) == 3.5   # 50% covered: 50/60 of the marks
    assert marks(["full", "none", "none", "none"]) == 1.5   # 25% covered
    assert marks(["none"] * 4) == 0.0                       # nothing is never lifted


def _diagram_rubric():
    q = "Develop a Use Case model. Identify actors, use cases and explain relationships."
    cs = [Criterion(id="c1", kind="all", point="Identifies three actors: Student, Librarian, Admin", marks=1, marks_each=1),
          Criterion(id="c2", kind="all", point="Explains one relationship between use cases", marks=1, marks_each=1),
          Criterion(id="c3", kind="all", point="States that actors are outside the system boundary", marks=1, marks_each=1)]
    return Rubric(qid="B-5", part="B", question=q, max_marks=3, source="key", criteria=cs)


def test_diagram_criteria_are_credited_when_a_diagram_is_drawn():
    answer = "Include means one use case calls another.\n=> use case diagram for Library System:"
    g = grade(criteria=[{"id": "c2", "verdict": "full", "quote": "one use case calls another"}])
    r = S.score_question(_diagram_rubric(), answer, g, set())
    by = {c["id"]: c for c in r["criteria"]}
    assert by["c1"]["verdict"] == by["c3"]["verdict"] == "full" and by["c1"].get("diagram_credit")
    assert "diagram_credited" in r["flags"] and r["awarded"] == 3.0
    assert not by["c2"].get("diagram_credit")  # the written explanation is still judged on its own


def test_no_diagram_credit_without_a_drawing():
    answer = "A use case diagram is a UML diagram that shows how users use the system."
    r = S.score_question(_diagram_rubric(), answer, grade(criteria=[]), set())
    assert r["awarded"] == 0.0 and "diagram_credited" not in r["flags"]


@pytest.mark.parametrize("text, expected", [
    ("[stickman figure drawn]", True), ("(stick figure)", True), ("=> use case diagram for Library Management System:", True),
    ("UML diagram for simple online shopping", True), ("Class Diagram is a structured diagram of UML that shows classes", False),
    ("A use case diagram shows the actors", False), ("no pictures here", False)])
def test_drawn_diagram_detection(text, expected):
    assert S.diagram_drawn(text) is expected

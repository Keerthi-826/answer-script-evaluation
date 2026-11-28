from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import llm
from pipeline.evaluation import rubric as R
from pipeline.evaluation.key_parser import align_key, parse_key
from pipeline.mapping_parser import parse_question_paper

FIX = Path(__file__).parent / "fixtures"
QP = (FIX / "QP.txt").read_text(encoding="utf-8")
KEY = (FIX / "Key.txt").read_text(encoding="utf-8")
ITEMS = {i.qid: i for i in parse_question_paper(QP)}
BLOCKS = {a.qid: b for b, a in zip(parse_key(KEY), align_key(parse_key(KEY), list(ITEMS.values()))) if a.qid}


def total(criteria):
    return round(sum(c.marks for c in criteria), 4)


def crit(**kw):
    return R.Criterion(**{"id": "c1", "kind": "all", "point": "p", **kw})


# ---------------------------------------------------------------- numbers and marks


def test_asked_count():
    assert R.asked_count("Mention any two characteristics of a good software product.") == 2
    assert R.asked_count("Give at least three reasons.") == 3
    assert R.asked_count("Explain the Waterfall Model.") is None
    assert R.asked_count("with one example for each") is None


def test_allocate_marks_units_and_sum():
    cs = [crit(id="c1"), crit(id="c2", kind="any_n", n=3)]
    R.allocate_marks(cs, 4)
    assert [c.marks for c in cs] == [1, 3] and cs[1].marks_each == 1
    cs = [crit(id=f"c{i}") for i in range(3)]
    R.allocate_marks(cs, 4)  # 4/3 does not divide evenly: totals still add up
    assert total(cs) == 4
    cs = [crit(kind="any_n", n=2)]
    R.allocate_marks(cs, 2)
    assert cs[0].marks_each == 1 and cs[0].marks == 2


def test_appears_in_is_exact_or_fuzzy():
    key = "Technical Feasibility: Determines whether the technology is available."
    assert R.appears_in("Technical", key) and R.appears_in("technical feasibility", key)
    assert R.appears_in("Tecnical", key)  # small OCR/typing slip
    assert not R.appears_in("Legal", key)


# ---------------------------------------------------------------- normalise


def raw(*criteria):
    return list(criteria)


A_KEY = BLOCKS["A-a"].answer
B2B_KEY = BLOCKS["B-2b"].answer


def test_normalise_valid_output():
    cs, flags = R.normalise_criteria(
        raw({"point": "Names two characteristics", "kind": "any_n", "n": 2,
             "accepted": ["Reliability", "Maintainability"]}),
        key_text=A_KEY, question=ITEMS["A-a"].question, max_marks=2,
    )
    assert flags == [] and len(cs) == 1 and cs[0].n == 2 and cs[0].marks == 2
    assert cs[0].accepted == ["Reliability", "Maintainability"] and cs[0].id == "c1"


def test_question_wording_overrides_the_models_n():
    cs, _ = R.normalise_criteria(
        raw({"point": "x", "kind": "any_n", "n": 1, "accepted": ["Reliability", "Maintainability"]}),
        key_text=A_KEY, question="Mention any two characteristics.", max_marks=2,
    )
    assert cs[0].n == 2


def test_items_not_in_the_key_are_dropped_and_flagged():
    cs, flags = R.normalise_criteria(
        raw({"point": "Gives types", "kind": "any_n", "n": 3,
             "accepted": ["Technical", "Economic", "Operational", "Quantum", "Astrological"]}),
        key_text=B2B_KEY, question="Explain its major types.", max_marks=4,
    )
    # The invented items are gone; the list is completed from the key's own list.
    assert "Quantum" not in cs[0].accepted and "Astrological" not in cs[0].accepted
    assert cs[0].accepted[:3] == ["Technical Feasibility", "Economic Feasibility", "Operational Feasibility"]
    assert "dropped_unsupported_items" in flags and "n_inferred" in flags


def test_n_is_reduced_when_too_few_items_survive():
    cs, flags = R.normalise_criteria(
        raw({"point": "x", "kind": "any_n", "n": 4, "accepted": ["Technical", "Quantum"]}),
        key_text=B2B_KEY, question="Explain types.", max_marks=4,
    )
    assert cs[0].n == 1 and "n_reduced" in flags and cs[0].marks == 4


def test_any_n_with_no_supported_items_becomes_all():
    cs, _ = R.normalise_criteria(
        raw({"point": "x", "kind": "any_n", "n": 2, "accepted": ["Quantum"]}),
        key_text=B2B_KEY, question="Explain.", max_marks=4,
    )
    assert cs[0].kind == "all" and cs[0].accepted == []


def test_source_ids_must_come_from_retrieval_and_need_alternatives():
    item = {"point": "x", "kind": "any_n", "n": 2, "accepted": ["Reliability", "Maintainability"],
            "alternatives_allowed": True, "source_ids": ["som9:ch1:1.1:p8:c1", "invented:id"]}
    cs, _ = R.normalise_criteria([item], key_text=A_KEY, question="any two", max_marks=2,
                                 evidence_ids={"som9:ch1:1.1:p8:c1"})
    assert cs[0].source_ids == ["som9:ch1:1.1:p8:c1"] and cs[0].alternatives_allowed
    cs, _ = R.normalise_criteria([item], key_text=A_KEY, question="List the characteristics.", max_marks=2,
                                 evidence_ids=set())
    assert cs[0].source_ids == [] and not cs[0].alternatives_allowed  # no count in the question, no real evidence


def test_any_n_questions_allow_textbook_backed_alternatives_by_default():
    item = {"point": "x", "kind": "any_n", "n": 2, "accepted": ["Reliability", "Maintainability"]}
    cs, _ = R.normalise_criteria([item], key_text=A_KEY, question="Mention any two characteristics.", max_marks=2)
    assert cs[0].alternatives_allowed  # open-ended: grading checks the textbook at that time
    cs, _ = R.normalise_criteria([item], key_text=A_KEY, question="Name the characteristics.", max_marks=2)
    assert not cs[0].alternatives_allowed
    plain = {"point": "x", "kind": "all", "n": 1, "accepted": []}
    cs, _ = R.normalise_criteria([plain], key_text=A_KEY, question="Mention any two.", max_marks=2)
    assert not cs[0].alternatives_allowed


@pytest.mark.parametrize("bad", [
    [],
    [{"point": "", "kind": "all", "n": 1, "accepted": []}],
])
def test_unusable_output_raises(bad):
    with pytest.raises(R.RubricError):
        R.normalise_criteria(bad, key_text=A_KEY, question="q", max_marks=2)


def test_five_separate_list_items_for_two_marks_cannot_be_repaired():
    five_types = [{"point": f"Explains {t}", "kind": "any_n", "n": 1, "accepted": [t]}
                  for t in ["Technical", "Economic", "Operational", "Legal", "Schedule"]]
    with pytest.raises(R.RubricError, match="scoring points"):  # merged to n=5, but 2 marks
        R.normalise_criteria(five_types, key_text=B2B_KEY, question="Explain the types.", max_marks=2)


def test_too_many_scoring_points_for_the_marks_raises():
    with pytest.raises(R.RubricError):
        R.normalise_criteria(
            [{"point": "x", "kind": "any_n", "n": 5, "accepted": ["Technical", "Economic", "Operational", "Legal", "Schedule"]}],
            key_text=B2B_KEY, question="Explain any five types.", max_marks=2,
        )


# ---------------------------------------------------------------- rule-based fallback


def test_heuristic_any_n_from_a_list_in_the_key():
    cs, flags = R.heuristic_criteria(A_KEY, ITEMS["A-a"].question, 2)
    assert len(cs) == 1 and cs[0].kind == "any_n" and cs[0].n == 2
    assert cs[0].accepted == ["Reliability", "Maintainability"] and total(cs) == 2


def test_heuristic_definition_plus_list():
    cs, flags = R.heuristic_criteria(B2B_KEY, ITEMS["B-2b"].question, 4)
    assert cs[0].kind == "all" and "practical" in cs[0].point
    assert cs[-1].kind == "any_n" and "Technical Feasibility" in cs[-1].accepted
    assert total(cs) == 4 and "rule_based" in flags and "n_inferred" in flags


def test_heuristic_every_question_of_the_sample_key_gets_a_valid_rubric():
    for qid, item in ITEMS.items():
        cs, flags = R.heuristic_criteria(BLOCKS[qid].answer, item.question, item.max_marks)
        assert cs and total(cs) == item.max_marks and len(cs) <= R.criteria_cap(item.max_marks), qid
        assert all(c.marks > 0 for c in cs)


def test_heuristic_rejects_an_empty_key():
    with pytest.raises(R.RubricError):
        R.heuristic_criteria("", "q", 2)


# ---------------------------------------------------------------- build_rubric


def hit(i, text="passage"):
    return SimpleNamespace(chunk=SimpleNamespace(id=i, text=text, source=f"Book, {i}"), cosine=0.7)


GOOD = {"criteria": [{"point": "Names two characteristics", "kind": "any_n", "n": 2,
                      "accepted": ["Reliability", "Maintainability"], "alternatives_allowed": True,
                      "source_ids": ["som9:ch1:1.1:p8:c1"]}]}


def fake(response):
    seen = []

    def call(prompt, schema):
        seen.append(prompt)
        if isinstance(response, Exception):
            raise response
        return response

    call.seen = seen
    return call


def test_build_rubric_with_model_output():
    call = fake(GOOD)
    block = BLOCKS["A-a"]
    r = R.build_rubric(ITEMS["A-a"], block, None, [hit("som9:ch1:1.1:p8:c1", "Essential attributes...")], call, "m")
    assert r.source == "key" and not r.needs_review and r.model == "m"
    assert r.criteria[0].alternatives_allowed and r.criteria[0].source_ids == ["som9:ch1:1.1:p8:c1"]
    assert r.reference == [{"id": "som9:ch1:1.1:p8:c1", "source": "Book, som9:ch1:1.1:p8:c1", "cosine": 0.7}]
    prompt = call.seen[0]
    assert "Mention any two characteristics" in prompt and "Reliability: The software should perform" in prompt
    assert "[som9:ch1:1.1:p8:c1] Essential attributes" in prompt and "(2 marks)" in prompt


@pytest.mark.parametrize("response", [
    {"criteria": []},
    {"criteria": [{"point": "  ", "kind": "all", "n": 1, "accepted": []}]},
    llm.LLMError("model not valid JSON"),
])
def test_bad_model_output_falls_back_to_the_rules_and_says_so(response):
    r = R.build_rubric(ITEMS["A-a"], BLOCKS["A-a"], None, [], fake(response), "m")
    assert r.source == "key-heuristic" and r.needs_review
    assert any(f.startswith("model_output_rejected") for f in r.flags) and "rule_based" in r.flags
    assert total(r.criteria) == 2


def test_no_model_uses_the_rules_directly():
    r = R.build_rubric(ITEMS["A-b"], BLOCKS["A-b"], None, [], None)
    assert r.source == "key-heuristic" and total(r.criteria) == 2


def test_question_without_a_key_uses_textbook_evidence():
    call = fake({"criteria": [{"point": "Defines software crisis from the passage", "kind": "all", "n": 1, "accepted": []}]})
    r = R.build_rubric(ITEMS["A-b"], None, None, [hit("ghz2:ch1:1.2:p4:c1", "software crisis means")], call)
    assert r.source == "textbook" and r.needs_review and total(r.criteria) == 2
    assert "no teacher's key" in call.seen[0]


def test_no_key_and_no_evidence_gives_no_rubric():
    r = R.build_rubric(ITEMS["A-b"], None, None, [], fake(GOOD))
    assert r.source == "none" and r.criteria == [] and "no_key_no_evidence" in r.flags


def test_low_alignment_is_flagged():
    a = SimpleNamespace(score=55.0, needs_confirmation=True)
    r = R.build_rubric(ITEMS["A-a"], BLOCKS["A-a"], a, [], fake(GOOD))
    assert "alignment_unconfirmed" in r.flags and r.needs_review


# ---------------------------------------------------------------- build_rubrics + edit


def test_build_all_resume_and_protect_teacher_edits(tmp_path):
    items = list(ITEMS.values())
    first = R.build_rubrics("ex1", items, KEY, llm_call=None, base=tmp_path)
    assert len(first["rubrics"]) == 15 and first["unaligned_key_blocks"] == []
    assert all(abs(sum(c["marks"] for c in r["criteria"]) - r["max_marks"]) < 0.01 for r in first["rubrics"])
    assert first["summary"]["countable_total"] == 30

    edited = R.update_rubric(
        "ex1", "A-a",
        [{"id": "c1", "kind": "any_n", "point": "Any two qualities", "n": 2, "marks_each": 1, "accepted": ["Reliability", "Maintainability", "Efficiency"]}],
        base=tmp_path,
    )
    assert edited.edited and edited.criteria[0].accepted[-1] == "Efficiency"

    calls = []
    R.build_rubrics("ex1", items, KEY, llm_call=lambda p, s: calls.append(1) or GOOD, base=tmp_path)
    assert calls == []  # everything is already built: nothing is redone
    R.build_rubrics("ex1", items, KEY, llm_call=lambda p, s: calls.append(1) or GOOD, force=True, base=tmp_path)
    assert len(calls) == 14  # forced rebuild skips only the hand-edited A-a
    saved = {r["qid"]: r for r in R.load_rubrics("ex1", tmp_path)["rubrics"]}
    assert saved["A-a"]["edited"] and saved["A-a"]["criteria"][0]["accepted"][-1] == "Efficiency"


def test_only_builds_the_requested_questions(tmp_path):
    out = R.build_rubrics("ex2", list(ITEMS.values()), KEY, llm_call=None, only={"A-a", "B-6"}, base=tmp_path)
    assert [r["qid"] for r in out["rubrics"]] == ["A-a", "B-6"]


def test_update_rubric_validates_marks(tmp_path):
    R.build_rubrics("ex3", list(ITEMS.values()), KEY, llm_call=None, only={"A-a"}, base=tmp_path)
    with pytest.raises(R.RubricError, match="add up"):
        R.update_rubric("ex3", "A-a", [{"kind": "all", "point": "x", "marks": 5}], base=tmp_path)
    with pytest.raises(R.RubricError):
        R.update_rubric("ex3", "A-a", [], base=tmp_path)
    with pytest.raises(KeyError):
        R.update_rubric("ex3", "Z-9", [{"kind": "all", "point": "x", "marks": 2}], base=tmp_path)
    ok = R.update_rubric("ex3", "A-a", [{"kind": "all", "point": "Anything", "marks": 2}], base=tmp_path)
    assert ok.criteria[0].marks == 2 and ok.edited


# ---------------------------------------------------------------- repairs for small-model mistakes

B3B_KEY = BLOCKS["B-3b"].answer


def test_mention_any_n_question_keeps_only_the_list_criterion():
    cs, flags = R.normalise_criteria(
        raw({"point": "Mentions two characteristics", "kind": "any_n", "n": 2, "accepted": ["Reliability", "Maintainability"]},
            {"point": "Explains each characteristic clearly", "kind": "all", "n": 1, "accepted": []}),
        key_text=A_KEY, question=ITEMS["A-a"].question, max_marks=2,
    )
    assert len(cs) == 1 and cs[0].kind == "any_n" and cs[0].marks == 2 and "simplified" in flags


def test_definition_plus_list_questions_are_not_simplified():
    cs, flags = R.normalise_criteria(
        raw({"point": "Defines elicitation", "kind": "all", "n": 1, "accepted": []},
            {"point": "Two techniques", "kind": "any_n", "n": 2, "accepted": ["Interviews", "Questionnaires"]}),
        key_text=BLOCKS["A-d"].answer, question=ITEMS["A-d"].question, max_marks=2,
    )
    assert [c.kind for c in cs] == ["all", "any_n"] and "simplified" not in flags


def test_split_list_is_merged_and_completed_from_the_key():
    # What Qwen actually produced for B-2b: one criterion per type, and only three types.
    fragmented = raw(
        {"point": "Defines a feasibility study", "kind": "all", "n": 1, "accepted": []},
        {"point": "Explains Technical Feasibility", "kind": "any_n", "n": 1, "accepted": ["Technical"]},
        {"point": "Explains Economic Feasibility", "kind": "any_n", "n": 1, "accepted": ["Economic"]},
        {"point": "Explains Operational Feasibility", "kind": "any_n", "n": 1, "accepted": ["Operational"]},
    )
    cs, flags = R.normalise_criteria(fragmented, key_text=B2B_KEY, question=ITEMS["B-2b"].question, max_marks=4)
    assert len(cs) == 2 and cs[0].kind == "all"
    assert cs[1].kind == "any_n" and cs[1].n == 3
    assert cs[1].accepted == ["Technical Feasibility", "Economic Feasibility", "Operational Feasibility",
                              "Legal Feasibility", "Schedule Feasibility"]  # a student writing "Legal" now counts
    assert "merged_split_list" in flags and total(cs) == 4 and [c.marks for c in cs] == [1, 3]


def test_sentences_posing_as_item_names_become_plain_points():
    sentences = ["The book is issued only when both C1 and C2 are true",
                 "In all other combinations, the request is rejected"]
    cs, flags = R.normalise_criteria(
        raw({"point": "Defines the conditions", "kind": "all", "n": 1, "accepted": []},
            {"point": "Assigns the actions", "kind": "any_n", "n": 2, "accepted": sentences}),
        key_text=B3B_KEY, question=ITEMS["B-3b"].question, max_marks=4,
    )
    assert [c.kind for c in cs] == ["all", "all"] and all(c.accepted == [] for c in cs)
    assert "list_not_names" in flags and total(cs) == 4


def test_key_list_names():
    assert R.key_list_names(A_KEY) == ["Reliability", "Maintainability"]
    assert R.key_list_names("no list here") == []


def test_list_completion_stays_inside_one_key_list():
    # Key with two separate lists: only the one the model drew from is used.
    key = ("Answer:\nActors:\n1. Student: x\n2. Librarian: y\n3. Administrator: z\n"
           "Major Use Cases:\n- Login\n- Search Book\n- Issue Book\n- Return Book\n"
           "Relationships:\n- include: a\n- extend: b\n")
    cs, _ = R.normalise_criteria(
        raw({"point": "Lists use cases", "kind": "any_n", "n": 3, "accepted": ["Login", "Search Book"]}),
        key_text=key, question="Identify the use cases.", max_marks=4,
    )
    assert cs[0].accepted == ["Login", "Search Book", "Issue Book", "Return Book"]
    assert R.key_lists(key) == [["Student", "Librarian", "Administrator"],
                                ["Login", "Search Book", "Issue Book", "Return Book"], ["include", "extend"]]


def test_duplicate_names_in_a_list_are_collapsed():
    assert R.key_lists("1. Customer: a\n2. Order: b\n3. Customer: c\n") == [["Customer", "Order"]]


def test_surplus_plain_criteria_are_merged_not_rejected():
    five = [{"point": f"Point {i} is covered by the answer", "kind": "all", "n": 1, "accepted": []} for i in range(1, 6)]
    cs, flags = R.normalise_criteria(five, key_text="x", question="Explain.", max_marks=4)
    assert len(cs) == 4 and "criteria_merged" in flags and total(cs) == 4
    assert "Point 4" in cs[-1].point and "Point 5" in cs[-1].point

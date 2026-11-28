import pytest

from pipeline.evaluation import scoring as S
from pipeline.evaluation.rubric import Criterion, Rubric
from pipeline.verification import reconcile as R
from pipeline.verification import vision as V


def rubric():
    cs = [Criterion(id="c1", kind="all", point="Identifies three actors: Student, Librarian", marks=1, marks_each=1),
          Criterion(id="c2", kind="all", point="Explains one relationship between use cases", marks=1, marks_each=1),
          Criterion(id="c3", kind="all", point="States that actors are outside the system boundary", marks=1, marks_each=1)]
    return Rubric(qid="B-5", part="B", question="Develop a Use Case model. Identify actors and use cases.",
                  max_marks=3, source="key", criteria=cs)


def fake(per_page, parts=None):
    """per_page: list of has_drawn_diagram answers, one per image in call order."""
    pages = iter(per_page)
    calls = []

    def call(prompt, schema, images):
        calls.append((prompt, len(images)))
        if "has_drawn_diagram" in schema["properties"]:
            return {"has_drawn_diagram": next(pages), "what_is_drawn": "ovals and stick figures"}
        return {"parts": [{"id": k, "visible": v} for k, v in (parts or {}).items()], "note": "ok"}

    return call, calls


def test_diagram_criteria_and_page_choice():
    assert [c.id for c in V.diagram_criteria(rubric())] == ["c1", "c3"]
    assert V.diagram_criteria(None) == []
    assert V.pages_to_show([9, 10], 11) == [9, 10, 11]   # the drawing can follow the caption
    assert V.pages_to_show([11], 11) == [11] and V.pages_to_show([], 11) == []


def test_a_drawing_is_found_page_by_page_and_the_parts_are_listed():
    call, calls = fake([False, True], parts={"c1": True, "c3": False})
    out = V.check_diagram("Develop a Use Case model.", rubric(), ["p10", "p11"], call)
    assert out["drawn"] is True and out["parts"] == {"c1": True, "c3": False} and out["drawn_page_positions"] == [1]
    assert [n for _, n in calls] == [1, 1, 1]  # one call per page, then one on the drawn page
    assert "system boundary" in calls[-1][0] and "Student" not in calls[-1][0]  # asks about kinds, not the key's names


def test_no_drawing_means_no_part_is_visible_and_no_second_call():
    call, calls = fake([False, False])
    out = V.check_diagram("Develop a Use Case model.", rubric(), ["a", "b"], call)
    assert out["drawn"] is False and out["parts"] == {"c1": False, "c3": False} and len(calls) == 2


def test_questions_without_diagram_criteria_or_images_are_not_checked():
    call, calls = fake([])
    plain = Rubric(qid="A-a", part="A", question="Define X.", max_marks=2, source="key",
                   criteria=[Criterion(id="c1", kind="all", point="Defines X", marks=2, marks_each=2)])
    assert V.check_diagram("Define X.", plain, ["img"], call)["checked"] is False
    assert V.check_diagram("q", rubric(), [], call)["checked"] is False and calls == []


ANSWER = "Include means one use case calls another.\nuse case diagram for the library system:"
GRADE = {"criteria": [{"id": "c2", "verdict": "full", "quote": "one use case calls another"}], "extra_credit": []}


def test_page_image_overrules_the_text_heuristic_in_scoring():
    # the caption makes the text heuristic credit the diagram parts ...
    assert S.score_question(rubric(), ANSWER, GRADE, set())["awarded"] == 3.0
    # ... but the page image says nothing is drawn
    none = {"checked": True, "drawn": False, "parts": {"c1": False, "c3": False}}
    r = S.score_question(rubric(), ANSWER, GRADE, set(), diagram=none)
    assert r["awarded"] == 1.0 and "diagram_credited" not in r["flags"]
    # and with no caption at all, a drawn diagram earns its parts
    drawn = {"checked": True, "drawn": True, "parts": {"c1": True, "c3": True}}
    r = S.score_question(rubric(), "Include means one use case calls another.", GRADE, set(), diagram=drawn)
    assert r["awarded"] == 3.0 and "diagram_credited" in r["flags"]
    only = {"checked": True, "drawn": True, "parts": {"c1": True, "c3": False}}
    assert S.score_question(rubric(), "x", GRADE, set(), diagram=only)["awarded"] == 2.0  # a part not drawn earns nothing
    unchecked = {"checked": False}
    assert S.score_question(rubric(), ANSWER, GRADE, set(), diagram=unchecked)["awarded"] == 3.0  # falls back


def test_with_mark_scores_a_saved_result_with_the_page_image():
    graded = S.score_question(rubric(), "Include means one use case calls another.", GRADE, set())
    question = {**graded, "qid": "B-5", "max_marks": 3.0}
    check = {"checked": True, "drawn": True, "parts": {"c1": True, "c3": True}}
    out = V.with_mark(question, rubric(), "Include means one use case calls another.", check)
    assert graded["awarded"] == 1.0 and out["awarded"] == 3.0
    assert V.with_mark(question, rubric(), "x", {"checked": False}) == {"checked": False}


def test_reconcile_queues_a_question_when_the_page_image_changes_the_mark():
    q = {"qid": "B-5", "awarded": 1.0, "max_marks": 3.0, "flags": ["diagram_question"], "status": "graded"}
    sel = {"reasons": ["visual:diagram_question"], "audit": False}
    r = R.reconcile_question(q, sel, {"awarded": 1.0}, {"checked": True, "drawn": True, "awarded": 3.0})
    assert r["needs_review"] and r["reasons"] == ["the page image changes the mark from 1 to 3"]
    same = R.reconcile_question(q, sel, {"awarded": 1.0}, {"checked": True, "drawn": False, "awarded": 1.0})
    assert not same.get("needs_review") or same["reasons"] == []
    assert not same["needs_review"]


@pytest.mark.parametrize("question, flagged", [
    ("Draw a UML Class Diagram for an Online Shopping System.", True),
    ("Develop a Use Case model for an Online Library System.", True),
    ("Construct a decision table for a library issue system.", True),
    ("What is a Use Case in UML? Mention the purpose of an actor in a Use Case diagram.", False),
])
def test_only_questions_that_ask_for_a_drawing_are_flagged_as_diagram_questions(question, flagged):
    from pipeline.evaluation import grader as G
    from pipeline.mapping_parser import QAItem
    item = QAItem(qid="Q", part="B", number="1", question=question, answer="x", max_marks=4, main="Q")
    assert ("diagram_question" in G.answer_flags(item, "some answer")) is flagged

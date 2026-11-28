from pathlib import Path

from pipeline.evaluation.key_parser import align_key, parse_key, read_key_text
from pipeline.mapping_parser import parse_question_paper

FIX = Path(__file__).parent / "fixtures"
KEY = (FIX / "Key.txt").read_text(encoding="utf-8")
ITEMS = parse_question_paper((FIX / "QP.txt").read_text(encoding="utf-8"))


def test_sample_key_has_15_blocks_in_order():
    blocks = parse_key(KEY)
    assert [b.label for b in blocks] == [
        "Q1", "Q2", "Q3", "Q4", "Q5",
        "Q1(a)", "Q1(b)", "Q2(a)", "Q2(b)", "Q3(a)", "Q3(b)", "Q4(a)", "Q4(b)", "Q5", "Q6",
    ]
    assert [b.part for b in blocks] == ["A"] * 5 + ["B"] * 10
    assert blocks[5].unit == "I" and blocks[9].unit == "II" and blocks[13].unit == "III"


def test_question_and_answer_split():
    blocks = {(b.part, b.label): b for b in parse_key(KEY)}
    a = blocks[("A", "Q1")]
    assert a.question == "Mention any two characteristics of a good software product."
    assert a.answer.startswith("Two characteristics of good software are:")
    assert "Maintainability: The software should be easy to modify" in a.answer
    assert "Q2" not in a.answer and "What is the Software Crisis" not in a.answer


def test_inline_answer_and_extra_question_line():
    b = {x.label: x for x in parse_key(KEY)}["Q3(b)"]
    assert b.question.startswith("Construct a decision table for an online library book issue system.")
    assert "valid member and has no overdue books" in b.question  # the "Question:" line
    assert b.answer.startswith("The conditions are:") and "Rule 4" in b.answer
    assert "Question:" not in b.answer


def test_diagram_references_stay_in_the_answer_text():
    b = {x.label: x for x in parse_key(KEY)}["Q5"]
    assert "Use Case Diagram (Page 7)" in b.answer


def test_alignment_of_the_sample_key_is_perfect():
    blocks = parse_key(KEY)
    aligned = align_key(blocks, ITEMS)
    assert [a.qid for a in aligned] == [i.qid for i in ITEMS]
    assert all(a.score >= 90 and not a.needs_confirmation for a in aligned)


def test_alignment_survives_wrong_numbering_by_using_the_text():
    swapped = KEY.replace("Q1. Mention any two", "Q4. Mention any two").replace(
        "Q4. What is requirements elicitation", "Q1. What is requirements elicitation"
    )
    aligned = {a.key_label: a for a in align_key(parse_key(swapped), ITEMS)}
    # blocks are the same objects, only their numbers changed: text decides
    by_q = {a.qid: a for a in align_key(parse_key(swapped), ITEMS)}
    assert by_q["A-a"].score >= 90 and by_q["A-d"].score >= 90
    assert not by_q["A-a"].by_number and not by_q["A-d"].by_number
    assert len(aligned) >= 5


def test_unmatched_key_block_is_reported_not_forced():
    extra = KEY + "\nQ7. Explain quantum chromodynamics in detail.\nAnswer: Gluons.\n"
    aligned = align_key(parse_key(extra), ITEMS)
    assert aligned[-1].qid is None and aligned[-1].needs_confirmation


def test_read_key_text_from_bytes_and_pdf():
    assert read_key_text("Q1. x\nAnswer: y").startswith("Q1.")  # plain text passes through
    assert read_key_text("é".encode("cp1252"), "key.txt") == "é"
    import fitz

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Q1. Define a process.")
    assert "Q1. Define a process." in read_key_text(doc.tobytes(), "key.pdf")

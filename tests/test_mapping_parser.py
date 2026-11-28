from pathlib import Path

from pipeline.mapping_parser import (
    exam_summary,
    parse_mapping,
    parse_question_paper,
    split_entries,
)

QP = (Path(__file__).parent / "fixtures" / "QP.txt").read_text(encoding="utf-8")

EXPECTED_IDS = [
    "A-a", "A-b", "A-c", "A-d", "A-e",
    "B-1a", "B-1b", "B-2a", "B-2b", "B-3a", "B-3b", "B-4a", "B-4b", "B-5", "B-6",
]


def by_id(items):
    return {i.qid: i for i in items}


def test_sample_paper_ids_in_order():
    items = parse_question_paper(QP)
    assert [i.qid for i in items] == EXPECTED_IDS


def test_sample_paper_marks():
    items = by_id(parse_question_paper(QP))
    assert all(items[f"A-{c}"].max_marks == 2 for c in "abcde")
    for qid in ["B-1a", "B-1b", "B-2a", "B-2b", "B-3a", "B-3b", "B-4a", "B-4b", "B-5", "B-6"]:
        assert items[qid].max_marks == 4, qid


def test_marks_are_removed_from_question_text():
    items = by_id(parse_question_paper(QP))
    assert items["B-1a"].question == "Explain the Generic Process Framework of Software Engineering."
    assert "(4M)" not in items["B-6"].question


def test_part_a_has_no_numbering_but_ids_include_part():
    items = by_id(parse_question_paper(QP))
    assert items["A-b"].question == "What is the Software Crisis?"
    assert items["B-2b"].question.startswith("What is a Feasibility Study?")
    assert items["A-b"].part == "A" and items["B-2b"].part == "B"


def test_main_questions_and_or_groups():
    items = by_id(parse_question_paper(QP))
    assert items["B-3a"].main == items["B-3b"].main == "B-3"
    assert items["B-5"].main == "B-5"
    assert items["B-1a"].or_group == items["B-2b"].or_group == "B-UNIT-I"
    assert items["B-3b"].or_group == items["B-4a"].or_group == "B-UNIT-II"
    assert items["B-5"].or_group == items["B-6"].or_group == "B-UNIT-III"
    assert items["A-a"].or_group is None


def test_exam_summary_counts_one_side_of_each_or():
    summary = exam_summary(parse_question_paper(QP))
    assert summary["parts"]["A"]["countable_marks"] == 10
    assert summary["parts"]["B"]["countable_marks"] == 20
    assert summary["countable_total"] == 30
    assert summary["missing_marks"] == []
    assert summary["or_groups"] == ["B-UNIT-I", "B-UNIT-II", "B-UNIT-III"]


def test_ocr_noise_and_page_markers_are_ignored():
    text = "--- QUESTION PAPER PAGE 1 ---\n" + QP.replace("PART-A", "PART - A") + \
        "\n--- QUESTION PAPER PAGE 2 ---\n"
    assert [i.qid for i in parse_question_paper(text)] == EXPECTED_IDS


OS_QP = """VIGNANA JYOTHI INSTITUTE
Operating Systems  Max Marks: 60
PART - A (5 x 2 = 10 Marks)
Answer ALL questions.
1. a) Define a process.
b) What is a semaphore?
c) Define thrashing.
PART - B (5 x 10 = 50 Marks)
UNIT - I
2. a) Explain paging with a neat diagram. [5M]
b) Explain segmentation. [5M]
OR
3. a) Explain the producer consumer problem. [5M]
b) Explain monitors with an example. [5M]
UNIT - II
4. a) Explain deadlock avoidance. [5M]
b) Explain the Banker's algorithm with an example. [5M]
"""


def test_other_paper_layout_numbered_part_a_item():
    items = by_id(parse_question_paper(OS_QP))
    assert list(items) == ["A-a", "A-b", "A-c", "B-2a", "B-2b", "B-3a", "B-3b", "B-4a", "B-4b"]
    assert items["B-2b"].max_marks == 5
    assert items["A-b"].max_marks == 2  # from the heading "5 x 2 = 10 Marks"
    assert items["B-2a"].or_group == items["B-3b"].or_group == "B-UNIT-I"
    assert items["B-4a"].or_group is None  # no OR in unit II


def test_paper_without_parts():
    items = parse_question_paper("1. Define a process. (2M)\n2. What is paging? (3M)\n")
    assert [i.qid for i in items] == ["1", "2"]
    assert items[1].max_marks == 3


# ------------------------------------------------------------------ mapping markdown


def md(*entries):
    return "\n\n".join(
        f"## Question {label}\n{question}\n**Answer:** {answer}"
        for label, question, answer in entries
    )


def test_split_entries_variants():
    text = (
        "## Question [1.a)]\nDefine a process.\n**Answer:** A program in execution.\n\n"
        "### Question b\nWhat is a semaphore?\n**Answer:**\nwait() and signal()\nused for sync.\n\n"
        "## Question c\nDefine thrashing.\n**Answer:** ANSWER NOT FOUND\n"
    )
    entries = split_entries(text)
    assert [e["label"] for e in entries] == ["1.a)", "b", "c"]
    assert entries[1]["answer"] == "wait() and signal()\nused for sync."
    assert entries[2]["answer"] == ""


def test_ambiguous_b_labels_resolved_by_question_text():
    # Every entry is labelled just "b" or "a": only the question text can tell them apart.
    markdown = md(
        ("a", "What is a Process? Define.", "A program in execution."),
        ("b", "What is a semaphore?", "An integer variable used for synchronisation."),
        ("a", "Explain paging with a neat diagram.", "Paging divides memory into frames."),
        ("b", "Explain segmentation.", "Segments are variable-sized."),
        ("b", "Explain the Banker's algorithm with an example.", "Safe sequence P1 P3."),
        ("a", "Explain deadlock avoidance.", "Needs future request info."),
    )
    qp = OS_QP.replace("Define a process.", "What is a Process? Define.")
    result = parse_mapping(markdown, qp)
    got = by_id(result.items)
    assert got["A-b"].answer.startswith("An integer variable")
    assert got["B-2b"].answer == "Segments are variable-sized."
    assert got["B-4b"].answer.startswith("Safe sequence")
    assert got["B-4a"].answer.startswith("Needs future")
    assert got["B-3a"].answer == "" and not got["B-3a"].attempted
    assert "B-3a: no entry in the mapping output." in result.warnings


def test_items_come_out_in_paper_order_even_if_model_reorders():
    markdown = md(
        ("5", "Develop a Use Case model for an Online Library Management System. Identify suitable actors, use cases, and explain the relationships between the use cases.", "Actors: student, librarian."),
        ("a", "Mention any two characteristics of a good software product.", "Reliability and maintainability."),
    )
    result = parse_mapping(markdown, QP)
    assert [i.qid for i in result.items] == EXPECTED_IDS
    got = by_id(result.items)
    assert got["B-5"].answer.startswith("Actors")
    assert got["A-a"].answer.startswith("Reliability")
    assert sum(i.attempted for i in result.items) == 2


def test_answer_not_found_and_marks_in_entry_question():
    markdown = md(
        ("B-6", "Draw a UML Class Diagram for a simple Online Shopping System and explain the major classes and relationships. (4M)", "ANSWER NOT FOUND"),
    )
    got = by_id(parse_mapping(markdown, QP).items)
    assert got["B-6"].answer == ""
    assert got["B-6"].match_score >= 60


def test_extra_entry_is_reported_not_lost():
    markdown = md(("a", "Mention any two characteristics of a good software product.", "x")) + \
        "\n\n## Question 99\nSomething totally unrelated about cooking.\n**Answer:** soup\n"
    result = parse_mapping(markdown, QP)
    assert by_id(result.items)["A-a"].answer == "x"
    assert any("soup" in e["answer"] for e in result.unmatched_entries) or \
        sum(i.attempted for i in result.items) == 2  # placed by order, flagged low-confidence
    assert result.warnings


def test_falls_back_to_model_labels_when_paper_is_unreadable():
    markdown = md(("1", "Define X", "an answer"), ("2", "Define Y", ""))
    result = parse_mapping(markdown, "garbled !!! ###")
    assert [i.qid for i in result.items] == ["1", "2"]
    assert result.items[0].answer == "an answer"
    assert result.warnings


def test_marks_printed_as_a_table_column_are_read():
    from pipeline.mapping_parser import _extract_marks
    assert _extract_marks("Explain the Generic Process. 4M CO1 BL2") == ("Explain the Generic Process.", 4.0)
    assert _extract_marks("Define X. 4M CO2 BL3 4M CO2 BL2") == ("Define X.", 4.0)  # repeated by the OCR
    assert _extract_marks("Draw a UML diagram. 4M CO3 BL4 ****") == ("Draw a UML diagram.", 4.0)
    assert _extract_marks("What is X? CO1 BL2") == ("What is X?", None)  # no marks printed: the part heading decides
    assert _extract_marks("Explain Y (4M)") == ("Explain Y", 4.0)

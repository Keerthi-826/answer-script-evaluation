from pathlib import Path

from pipeline.evaluation.key_parser import parse_key
from pipeline.evaluation.structural import check_decision_table, describe_decision_table, is_decision_table_question

KEY = (Path(__file__).parent / "fixtures" / "Key.txt").read_text(encoding="utf-8")

GOOD = """Decision table
Conditions / Actions   R1  R2  R3  R4
Valid member?          Y   Y   N   N
No overdue books?      Y   N   Y   N
Issue book             X   -   -   -
Reject request         -   X   X   X"""


def test_the_keys_own_table_is_complete():
    block = {b.label: b for b in parse_key(KEY)}["Q3(b)"]
    r = check_decision_table(block.answer)
    assert r["conditions"] == 2 and r["rules"] == 4 and r["complete"] and r["actions"] == 2
    assert r["missing_combinations"] == 0


def test_spaces_pipes_and_true_false_are_accepted():
    r = check_decision_table("Member | T | T | F | F\nNo overdue | T | F | T | F\nIssue | X | - | - | -")
    assert r["complete"] and r["rules"] == 4


def test_incomplete_table_reports_missing_rules():
    r = check_decision_table("Valid member? Y Y N\nNo overdue books? Y N Y\nIssue X - -")
    assert r["rules"] == 3 and not r["complete"] and r["missing_combinations"] == 1
    assert "INCOMPLETE" in describe_decision_table(r)


def test_duplicate_rule_columns_are_not_complete():
    r = check_decision_table("A? Y Y N N\nB? Y Y N N\nAct X X - -")
    assert not r["complete"] and r["distinct_rules"] == 2


def test_three_conditions_need_eight_rules():
    rows = ["C1 Y Y Y Y N N N N", "C2 Y Y N N Y Y N N", "C3 Y N Y N Y N Y N", "Act X - - - - - - X"]
    assert check_decision_table("\n".join(rows))["complete"]
    assert not check_decision_table("\n".join(rows[:1] + rows[1:2] + ["C3 Y N Y N Y N Y Y", rows[3]]))["complete"]


def test_ragged_rows_are_reported():
    r = check_decision_table("A? Y Y N N\nB? Y N Y\nAct X - -")
    assert r["ragged"] and not r["complete"]


def test_no_grid_in_prose():
    assert check_decision_table("A decision table lists conditions and actions in rows and columns.") is None
    assert "No decision-table grid" in describe_decision_table(None)
    assert check_decision_table("") is None


def test_question_detector():
    assert is_decision_table_question("Construct a decision table for an online library")
    assert not is_decision_table_question("Draw a UML class diagram")

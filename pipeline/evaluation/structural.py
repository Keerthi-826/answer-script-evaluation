"""Checks done by code, not by the model, on parts of an answer that have a fixed shape."""

from __future__ import annotations

import re
from itertools import product

_COND = {"Y", "N", "T", "F", "YES", "NO", "TRUE", "FALSE"}
_ACTION = {"X", "-", "–", "—", "✓", "✔", "*", "×"}
_TRUE = {"Y", "T", "YES", "TRUE"}


def is_decision_table_question(question: str) -> bool:
    return "decision table" in question.lower()


def check_decision_table(answer: str) -> dict | None:
    """Parse a transcribed decision table and test whether its rule set is complete.

    Condition rows are lines whose cells are all Y/N (or T/F); action rows end in
    X/-/tick marks. With *c* conditions a complete table has 2**c distinct rule columns.
    Returns ``None`` when the answer contains no recognisable grid.
    """
    conditions: list[list[str]] = []
    actions: list[list[str]] = []
    for line in answer.splitlines():
        tokens = [t for t in re.split(r"[\s|,;\t]+", line.strip().upper()) if t]
        cells: list[str] = []
        while tokens and (tokens[-1] in _COND or tokens[-1] in _ACTION):
            cells.insert(0, tokens.pop())
        if len(cells) < 2 or not tokens:
            continue  # needs a row label and at least two rule columns
        if all(c in _COND for c in cells):
            conditions.append(["Y" if c in _TRUE else "N" for c in cells])
        elif all(c in _ACTION for c in cells):
            actions.append(["X" if c in {"X", "✓", "✔", "*", "×"} else "-" for c in cells])
    if not conditions:
        return None
    rules = max(len(row) for row in conditions)
    if any(len(row) != rules for row in conditions):
        return {"conditions": len(conditions), "rules": rules, "complete": False,
                "missing_combinations": None, "actions": len(actions), "ragged": True}
    columns = {tuple(row[i] for row in conditions) for i in range(rules)}
    wanted = set(product("YN", repeat=len(conditions)))
    return {
        "conditions": len(conditions),
        "rules": rules,
        "distinct_rules": len(columns),
        "complete": columns == wanted and rules == len(wanted),
        "missing_combinations": len(wanted - columns),
        "actions": len(actions),
        "ragged": False,
    }


def describe_decision_table(result: dict | None) -> str:
    if result is None:
        return "No decision-table grid could be read in the answer."
    if result.get("ragged"):
        return (f"The answer has {result['conditions']} condition rows of unequal length, "
                "so the grid is incomplete or garbled.")
    state = "complete" if result["complete"] else f"INCOMPLETE ({result['missing_combinations']} combination(s) missing)"
    return (f"The student's table has {result['conditions']} condition row(s), {result['rules']} rule "
            f"column(s) and {result['actions']} action row(s); with {result['conditions']} conditions "
            f"{2 ** result['conditions']} rules are needed, so it is {state}.")

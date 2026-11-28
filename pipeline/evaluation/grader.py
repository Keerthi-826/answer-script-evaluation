"""Agent 3b: grade one student answer against its rubric.

The model judges each criterion and quotes the student's own words. It never adds up
marks: ``scoring.score_question`` verifies the quotes, counts listed items and does the
arithmetic, so a wrong or invented quote cannot earn credit.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Callable

from pipeline import llm
from pipeline.mapping_parser import MATCH_OK, QAItem

from .rubric import Rubric
from .scoring import score_question
from .structural import check_decision_table, describe_decision_table, is_decision_table_question

PROMPT_VERSION = "grader-v3"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
MAX_NEW_TOKENS = 900
NUM_CTX = 8192
MAX_ANSWER_WORDS = 700  # longer answers are cut for the model (code still checks the full text)
SUPPORT_ANSWER_WORDS = 250  # words of the answer added to the evidence search
EVIDENCE_TOKENS = 1200
EVIDENCE_CHARS = 900
UNCLEAR_RATIO = 0.10

GRADE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["full", "partial", "none"]},
                    "quote": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quote": {"type": "string"},
                                "source_ids": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["name", "quote"],
                        },
                    },
                },
                "required": ["id", "verdict", "quote", "items"],
            },
        },
        "extra_credit": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "point": {"type": "string"},
                    "quote": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["point", "quote", "source_ids"],
            },
        },
        "justification": {"type": "string"},
    },
    "required": ["analysis", "criteria", "justification"],
}

ITEMS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "quote": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "quote"],
            },
        }
    },
    "required": ["items"],
}

_TABLE_POINT = re.compile(r"\b(rules?|table|combinations?)\b", re.I)
_DIAGRAM = re.compile(r"\b(draw|sketch|decision table|use case model|construct a)\b", re.I)  # asks for a drawing, not about one
LLMCall = Callable[[str, dict[str, Any]], dict[str, Any]]


def default_llm_call(model: str, ollama_url: str) -> LLMCall:
    def call(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        return llm.generate_json(prompt, schema, model, ollama_url, MAX_NEW_TOKENS, num_ctx=NUM_CTX)

    return call


def format_rubric(rubric: Rubric) -> str:
    lines = []
    for c in rubric.criteria:
        marks = f"{c.marks:g} mark{'s' if c.marks != 1 else ''}"
        if c.kind == "any_n":
            lines.append(f"{c.id} [any_n: the student needs {c.n} of the listed items, {c.marks_each:g} mark each]: {c.point}")
            lines.append(f"    Listed items: {'; '.join(c.accepted)}")
            if c.alternatives_allowed:
                lines.append("    Other reasonable, correct items also count (give the id of a textbook passage below that supports them, if any).")
        else:
            lines.append(f"{c.id} [all, {marks}]: {c.point}")
    return "\n".join(lines)


def grader_prompt(
    question: str, max_marks: float, rubric: Rubric, evidence: str, answer: str, structural_note: str = ""
) -> str:
    note = f"\nSTRUCTURAL CHECK (computed by a program, trust it):\n{structural_note}\n" if structural_note else ""
    return f"""You are an examiner. Grade the student's answer against the rubric the way a fair teacher marks a university written exam: judge the idea, not the wording, and give credit when the student shows the right idea even if it is brief, informal or incomplete. Use \"none\" only when the point is truly absent or wrong. You do NOT add up marks; you only judge each criterion.

QUESTION ({max_marks:g} marks): {question}

RUBRIC:
{format_rubric(rubric)}

TEXTBOOK PASSAGES (each starts with its id in brackets; they may support correct answers the rubric does not list):
{evidence}
{note}
STUDENT ANSWER (handwriting OCR; [UNCLEAR] marks unreadable words; ignore spelling and grammar):
<<<
{answer}
>>>

First write "analysis": for each criterion one short clause saying what the student wrote for it, or that it is missing. Then give the verdicts, which must agree with your analysis.

For every rubric criterion return one entry with its "id":
- "all" criterion: verdict "full" if clearly met, "partial" if only partly met, brief or loosely worded (a correct but vague statement is "partial", not "none"), "none" if absent. "quote" = the exact words copied from the student answer that justify it ("" if none).
- "any_n" criterion: put each distinct item the student actually gave in "items" ("name" = the rubric's name for it, "quote" = the student's exact words). Set the verdict from how many items were given: all needed = "full", some = "partial", none = "none"; "quote" = "".
- A correct point worded differently from the rubric earns credit. A correct item the rubric does not list still counts when it is a reasonable answer to the question: list it as an item, and put the id of a textbook passage that supports it in "source_ids" if there is one (leave it empty if none).
- Do not reward text that is only related to the topic, or copied from the question. Do not penalise [UNCLEAR] words.
- "extra_credit": other correct, relevant points NOT covered by any criterion that a textbook passage supports (id in "source_ids"). Usually empty.
- "justification": one sentence of at most 25 words.
EXAMPLE (a different question: "Mention any two colours" with an "any_n" criterion c1, and "Define a rainbow" with an "all" criterion c2; student wrote "Red and blue. A rainbow is light split into colours."):
{{"analysis": "c1: student gave red and blue. c2: rainbow defined as light split into colours.", "criteria": [{{"id": "c1", "verdict": "full", "quote": "", "items": [{{"name": "Red", "quote": "Red", "source_ids": []}}, {{"name": "Blue", "quote": "blue", "source_ids": []}}]}}, {{"id": "c2", "verdict": "full", "quote": "light split into colours", "items": []}}], "extra_credit": [], "justification": "Both criteria met."}}
Return JSON only."""


def items_prompt(question: str, accepted: list[str], alternatives: bool, evidence: str, answer: str) -> str:
    extra = ""
    if alternatives:
        extra = (
            "\nYou may also list another reasonable, correct item the student gave; put the id of a textbook passage "
            "below that supports it in source_ids if there is one (leave it empty if none).\n\nTEXTBOOK PASSAGES:\n"
            + evidence + "\n"
        )
    return f"""Question: {question}

STUDENT ANSWER:
<<<
{answer}
>>>

LISTED ITEMS: {'; '.join(accepted)}

Which of the LISTED ITEMS does the student's answer give? An item counts if the student names it or describes it, even loosely or in other words (e.g. 'does not wear out' counts for a property of software being non-wearing). List each one once, using the listed name, with the student's exact words as the quote. If none are given, return an empty list.{extra}
Return JSON only: {{"items": [{{"name": "...", "quote": "...", "source_ids": []}}]}}"""


def format_evidence(hits: list[Any]) -> str:
    return "\n".join(f"[{h.chunk.id}] {h.chunk.text[:EVIDENCE_CHARS]}" for h in hits) or "(none)"


def answer_flags(item: QAItem, answer: str) -> set[str]:
    flags: set[str] = set()
    words = answer.split()
    unclear = sum(w.upper().startswith("[UNCLEAR") for w in words)
    if "[OCR FAILED]" in answer or (words and unclear / len(words) > UNCLEAR_RATIO):
        flags.add("ocr_uncertain")
    if item.match_score and item.match_score < MATCH_OK:
        flags.add("mapping_uncertain")
    if _DIAGRAM.search(item.question):
        flags.add("diagram_question")
    if len(words) > MAX_ANSWER_WORDS:
        flags.add("long_answer_truncated")
    return flags


def _base(item: QAItem, rubric: Rubric | None, model: str) -> dict[str, Any]:
    return {
        "qid": item.qid, "part": item.part, "main": item.main, "or_group": item.or_group,
        "question": item.question, "max_marks": float(item.max_marks or 0),
        "awarded": 0.0, "status": "graded", "criteria": [], "extra_credit": [],
        "justification": "", "evidence": [], "flags": [], "model": model,
        "prompt_version": PROMPT_VERSION, "rubric_source": rubric.source if rubric else "none",
        "rubric_edited": bool(rubric and rubric.edited),
    }


def grade_item(
    item: QAItem,
    rubric: Rubric | None,
    *,
    kb: Any | None,
    llm_call: LLMCall,
    model: str = "",
) -> dict[str, Any]:
    result = _base(item, rubric, model)
    answer = item.answer.strip()
    if rubric is None or not rubric.criteria:
        result.update(status="no_rubric", flags=["no_rubric"])
        return result
    if not answer:
        result.update(status="not_attempted", justification="No answer was found for this question.")
        return result

    flags = answer_flags(item, answer)
    words = answer.split()
    shown = " ".join(words[:MAX_ANSWER_WORDS]) if len(words) > MAX_ANSWER_WORDS else answer

    structural_note = ""
    if is_decision_table_question(item.question):
        table = check_decision_table(answer)
        structural_note = describe_decision_table(table)
        if table is None or not table.get("complete"):
            flags.add("decision_table_incomplete")
        result["structural_check"] = table

    hits: list[Any] = []
    if kb is not None:
        query = f"{item.question} {' '.join(words[:SUPPORT_ANSWER_WORDS])}"
        hits = kb.search(query, 5, budget_tokens=EVIDENCE_TOKENS)
    evidence_ids = {h.chunk.id for h in hits}
    result["evidence"] = [h.chunk.id for h in hits]
    result["evidence_sources"] = [h.chunk.source for h in hits]
    if not hits and rubric.source != "key":
        flags.add("low_evidence")  # nothing to back a rubric that came from the textbook

    prompt = grader_prompt(item.question, result["max_marks"], rubric, format_evidence(hits), shown, structural_note)
    try:
        raw = llm_call(prompt, GRADE_SCHEMA)
    except llm.LLMError as exc:
        result.update(status="grading_failed", justification=str(exc)[:200], flags=sorted(flags | {"grading_failed"}))
        return result

    caps = {}
    if is_decision_table_question(item.question) and "decision_table_incomplete" in flags:
        caps = {c.id: "partial" for c in rubric.criteria if c.kind == "all" and _TABLE_POINT.search(c.point)}

    scored = score_question(rubric, answer, raw, evidence_ids, caps)
    # A small model sometimes praises the answer but lists no items. Where nothing was
    # counted for a list criterion, ask the narrower question once more.
    raw = copy.deepcopy(raw)  # never edit the caller's (or the model's) object in place
    by_id = {c.get("id"): c for c in raw.get("criteria", []) if isinstance(c, dict)}
    retried = False
    for crit, outcome in zip(rubric.criteria, scored["criteria"]):
        if crit.kind != "any_n" or outcome["items"]:
            continue
        try:
            second = llm_call(
                items_prompt(item.question, crit.accepted, crit.alternatives_allowed,
                             format_evidence(hits), shown),
                ITEMS_SCHEMA,
            )
        except llm.LLMError:
            continue
        entry = by_id.setdefault(crit.id, {"id": crit.id, "verdict": "none", "quote": ""})
        entry["items"] = second.get("items", [])
        if entry["items"]:
            entry["verdict"] = "partial"
            retried = True
    if retried:
        raw["criteria"] = list(by_id.values())
        scored = score_question(rubric, answer, raw, evidence_ids, caps)
        flags.add("items_rechecked")
    result.update(
        awarded=scored["awarded"], criteria=scored["criteria"], extra_credit=scored["extra_credit"],
        extra_marks=scored["extra_marks"], raw_marks=scored["raw_marks"],
        justification=" ".join(str(raw.get("justification", "")).split())[:300],
        flags=sorted(flags | set(scored["flags"])),
    )
    return result

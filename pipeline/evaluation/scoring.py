"""Deterministic scoring: verify the model's evidence, add up marks, apply the OR rule.

The model decides, for each rubric criterion, whether it was met and quotes the words
that show it. Everything after that is code: quotes are checked against the student's
answer, listed items are counted, marks are added and rounded, and the OR choice between
whole main questions is made by taking the higher total.
"""

from __future__ import annotations

import math
import re
from typing import Any

from rapidfuzz import fuzz

from .rubric import Criterion, Rubric

PARTIAL_FACTOR = 0.75  # a "partial" verdict earns three quarters of the criterion (tuned on 3 real scripts)
FULL_CREDIT_AT = 0.6  # an answer covering this share of the rubric earns full marks (tuned on real scripts)
UNSOURCED_ITEM_FACTOR = 0.5  # a reasonable unlisted item with no textbook passage earns half
EXTRA_MARKS_EACH = 0.5  # one valid, textbook-backed extra point
QUOTE_MIN = 85  # fuzzy match needed for a quote to count as found in the answer
ITEM_MIN = 80  # fuzzy match between a claimed item and a rubric's accepted item
VERDICTS = ("full", "partial", "none")
_DOWN = {"full": "partial", "partial": "none", "none": "none"}


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


FRAGMENT_SHARE = 0.7  # share of a stitched quote's text that must be found in the answer
_FRAGMENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+|\.\.\.|\u2026")


def _found(fragment: str, answer_norm: str) -> bool:
    return len(fragment) >= 3 and (fragment in answer_norm or fuzz.partial_ratio(fragment, answer_norm) >= QUOTE_MIN)


def quote_found(quote: str, answer: str) -> bool:
    """Is the quote really in the answer? A model often joins separate sentences into one
    "quote", so a quote that is not found whole is checked piece by piece."""
    q, a = norm(quote), norm(answer)
    if len(q) < 3 or not a:
        return False
    if _found(q, a):
        return True
    pieces = [norm(p) for p in _FRAGMENT_SPLIT.split(quote)]
    pieces = [p for p in pieces if len(p) >= 12]
    if len(pieces) < 2:
        return False
    found = sum(len(p) for p in pieces if _found(p, a))
    return found / sum(len(p) for p in pieces) >= FRAGMENT_SHARE


def match_accepted(name: str, accepted: list[str]) -> str | None:
    """The rubric's accepted item that ``name`` refers to, if any."""
    n = norm(name)
    if not n:
        return None
    best, best_score = None, 0.0
    for entry in accepted:
        e = norm(entry)
        if not e:
            continue
        score = 100.0 if (n == e or n in e or e in n) else fuzz.token_set_ratio(n, e)
        if score > best_score:
            best, best_score = entry, score
    return best if best_score >= ITEM_MIN else None


_DIAGRAM_QUESTION = re.compile(r"\b(diagram|draw|use case model)\b", re.I)
# a criterion asking the student to identify / list / show the parts of the diagram itself
_DIAGRAM_POINT = re.compile(
    r"^\W*(identif|list|include|show|draw|label|state)\w*\b.*\b(actors?|use cases?|boundary|boundaries|classes|"
    r"attributes|methods|entities|objects|components|nodes|lifelines|symbols?)\b", re.I)
# The handwriting reader marks a drawing with a bracketed note ("[stickman figure drawn]") or leaves its caption
# ("=> use case diagram for Library System:"). A sentence about diagrams in general ("... diagram is a ...") does not count.
_DRAWN_MARK = re.compile(r"[\[(][^\])\n]*\b(drawn|diagram|figure|sketch|stick ?(?:man|figure)|image)\b[^\])\n]*[\])]", re.I)
_DRAWN_CAPTION = re.compile(
    r"^[\s=>\-•*\d.)]*(?:\w+\s+){0,3}diagram\s+(?:for|of)\b(?!.*\b(?:is|are|shows?)\b)[^\n]{0,90}$", re.I | re.M)


def diagram_drawn(answer: str) -> bool:
    return bool(_DRAWN_MARK.search(answer) or _DRAWN_CAPTION.search(answer))


def is_diagram_criterion(c: Criterion) -> bool:
    return bool(_DIAGRAM_POINT.search(c.point))


def grade_from_result(question: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Rebuild the model's JSON (verdicts, quotes, items) and its evidence ids from a saved question result,
    so that the same verdicts can be scored again under other rules (for example with a page-image checklist)."""
    criteria = [{"id": c["id"], "verdict": c["verdict"], "quote": c.get("quote", ""),
                 "source_ids": c.get("source_ids", []),
                 "items": [{"name": i["name"], "quote": i.get("quote", ""), "source_ids": i.get("source_ids", [])}
                           for i in c.get("items", [])]} for c in question["criteria"]]
    extra = [{"point": x["point"], "quote": x["quote"], "source_ids": x["source_ids"]}
             for x in question.get("extra_credit", [])]
    ids = {sid for c in criteria for sid in c["source_ids"]}
    ids |= {sid for c in criteria for i in c["items"] for sid in i["source_ids"]}
    ids |= {sid for x in extra for sid in x["source_ids"]}
    return {"criteria": criteria, "extra_credit": extra}, ids


def round_half(x: float) -> float:
    return math.floor(x * 2 + 0.5) / 2


# --------------------------------------------------------------------------- one question


def score_question(
    rubric: Rubric,
    answer: str,
    grade: dict[str, Any],
    evidence_ids: set[str],
    caps: dict[str, str] | None = None,
    diagram: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn the model's judgement into verified marks. ``grade`` is the model's JSON.

    ``caps`` maps a criterion id to the highest verdict it may receive (set by code from
    structural checks, e.g. an incomplete decision table cannot earn "full"). ``diagram`` is agent 4's page-image
    checklist: when it was checked, it decides which diagram criteria are credited instead of the text heuristic.
    """
    flags: set[str] = set()
    by_id = {c.get("id"): c for c in grade.get("criteria", []) if isinstance(c, dict)}
    results: list[dict[str, Any]] = []

    for criterion in rubric.criteria:
        given = by_id.get(criterion.id, {})
        if criterion.kind == "any_n":
            results.append(_score_any_n(criterion, given, answer, evidence_ids, flags))
        else:
            results.append(_score_all(criterion, given, answer, evidence_ids, flags, (caps or {}).get(criterion.id)))

    if _DIAGRAM_QUESTION.search(rubric.question):
        if diagram and diagram.get("checked"):
            seen = diagram.get("parts", {}) if diagram.get("drawn") else {}
            credit = {cid for cid, visible in seen.items() if visible}
        else:
            credit = {c.id for c in rubric.criteria if is_diagram_criterion(c)} if diagram_drawn(answer) else set()
        # The marks for the parts of a drawn diagram are given to the student. A teacher should check the diagram.
        for c, r in zip(rubric.criteria, results):
            if c.id in credit and is_diagram_criterion(c) and r["verdict"] != "full":
                r.update(verdict="full", awarded=round(c.marks, 4), quote="(diagram drawn)", diagram_credit=True)
                flags.add("diagram_credited")

    base = sum(r["awarded"] for r in results)
    unmet = max(0.0, rubric.max_marks - base)
    extra, extra_total = [], 0.0
    for e in grade.get("extra_credit", []) or []:
        sources = [s for s in e.get("source_ids", []) if s in evidence_ids]
        if sources and quote_found(e.get("quote", ""), answer) and str(e.get("point", "")).strip():
            extra.append({"point": e["point"], "quote": e["quote"], "source_ids": sources})
    extra_total = min(len(extra) * EXTRA_MARKS_EACH, unmet)
    if extra_total > 0:
        flags.add("alternative_credit")
    elif extra:
        extra = []  # nothing left to earn: the criteria already total the maximum

    raw = base + extra_total
    # Teachers give full marks to an adequate answer, not only to one that hits every key point.
    scaled = rubric.max_marks * min(1.0, raw / (rubric.max_marks * FULL_CREDIT_AT)) if rubric.max_marks else 0.0
    awarded = min(rubric.max_marks, max(0.0, round_half(scaled)))
    return {
        "criteria": results,
        "extra_credit": extra,
        "extra_marks": round(extra_total, 4),
        "raw_marks": round(base + extra_total, 4),
        "awarded": awarded,
        "flags": sorted(flags),
    }


def _score_all(
    c: Criterion, given: dict, answer: str, evidence_ids: set[str], flags: set[str], cap: str | None = None
) -> dict:
    verdict = given.get("verdict") if given.get("verdict") in VERDICTS else "none"
    quote = str(given.get("quote", "") or "")
    if verdict != "none" and not quote_found(quote, answer):
        verdict = _DOWN[verdict]  # credit without checkable evidence is cut by one level
        flags.add("unverified_quote")
    if cap == "partial" and verdict == "full":
        verdict = "partial"
        flags.add("capped_by_structure")
    sources = [s for s in given.get("source_ids", []) or [] if s in evidence_ids]
    if verdict != "none" and sources:
        flags.add("alternative_credit")
    factor = {"full": 1.0, "partial": PARTIAL_FACTOR, "none": 0.0}[verdict]
    return {
        "id": c.id, "kind": "all", "point": c.point, "marks": c.marks, "verdict": verdict,
        "awarded": round(c.marks * factor, 4), "quote": quote if verdict != "none" else "",
        "items": [], "source_ids": sources if verdict != "none" else [],
    }


def _score_any_n(c: Criterion, given: dict, answer: str, evidence_ids: set[str], flags: set[str]) -> dict:
    counted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen: set[str] = set()
    claimed = given.get("items", []) or []
    if not claimed and given.get("verdict") in ("full", "partial"):
        # The model credited the criterion but put the items in "quote" instead of
        # "items": recover the rubric's listed items that its quote names. They are
        # still checked against the student's answer below.
        text = str(given.get("quote", "") or "")
        claimed = [{"name": a, "quote": a, "source_ids": []} for a in c.accepted if quote_found(a, text)]
        if claimed:
            flags.add("items_recovered")
    for item in claimed:
        name = str(item.get("name", "")).strip()
        quote = str(item.get("quote", "") or "")
        if not name:
            continue
        listed = match_accepted(name, c.accepted)
        sources = [s for s in item.get("source_ids", []) or [] if s in evidence_ids]
        if listed:
            key, origin = norm(listed), "key"
        elif c.alternatives_allowed and sources:
            key, origin = norm(name), "alternative"
        elif c.alternatives_allowed:
            key, origin = norm(name), "unsourced"  # plausible, but no passage backs it: half credit, flagged
        else:
            rejected.append({"name": name, "reason": "not in the key's list and not backed by the textbook"})
            continue
        if key in seen:
            continue  # the same item named twice earns once
        if not (quote_found(quote, answer) or quote_found(name, answer)):
            rejected.append({"name": name, "reason": "not found in the student's answer"})
            flags.add("unverified_quote")
            continue
        seen.add(key)
        counted.append({"name": listed or name, "quote": quote, "origin": origin,
                        "source_ids": sources if origin == "alternative" else []})
        if origin == "alternative":
            flags.add("alternative_credit")
        elif origin == "unsourced":
            flags.add("unsourced_alternative")
    weight = sum(UNSOURCED_ITEM_FACTOR if i["origin"] == "unsourced" else 1.0 for i in counted)
    k = min(weight, c.n)
    verdict = "full" if k >= c.n else ("partial" if k else "none")
    return {
        "id": c.id, "kind": "any_n", "point": c.point, "marks": c.marks, "n": c.n,
        "marks_each": c.marks_each, "verdict": verdict, "awarded": round(k * c.marks_each, 4),
        "quote": "", "items": counted, "rejected_items": rejected, "source_ids": [],
    }


# --------------------------------------------------------------------------- totals


def compute_totals(
    results: list[dict[str, Any]],
    items: list[Any],
    boundary_marks: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Part and overall totals. Where a unit offers a choice (OR), the higher main question counts."""
    by_qid = {r["qid"]: r for r in results}
    mains: dict[str, dict[str, Any]] = {}
    for item in items:
        m = mains.setdefault(item.main, {"main": item.main, "part": item.part, "group": item.or_group,
                                          "qids": [], "max": 0.0, "total": 0.0, "attempted": 0, "parts": 0})
        r = by_qid.get(item.qid)
        m["qids"].append(item.qid)
        m["max"] += float(item.max_marks or 0)
        m["parts"] += 1
        if r:
            m["total"] += r.get("awarded", 0.0)
            m["attempted"] += 1 if r.get("status") == "graded" else 0

    flags: list[str] = []
    counted_mains: set[str] = set()
    or_choices: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for m in mains.values():
        if m["group"]:
            grouped.setdefault(m["group"], []).append(m)
        else:
            counted_mains.add(m["main"])
    for group, members in grouped.items():
        attempted = [m for m in members if m["attempted"]]
        pool = attempted or members
        best = max(pool, key=lambda m: (m["total"], -members.index(m)))  # ties: the first one
        counted_mains.add(best["main"])
        or_choices[group] = {
            "counted": best["main"],
            "totals": {m["main"]: round(m["total"], 4) for m in members},
            "both_answered": len(attempted) > 1,
        }
        if len(attempted) > 1 and any(m["attempted"] < m["parts"] for m in attempted):
            flags.append("or_mixed")  # parts answered from both sides of an OR

    totals: dict[str, float] = {}
    counted_qids: list[str] = []
    maximum = 0.0
    for m in mains.values():
        if m["main"] not in counted_mains:
            continue
        totals[m["part"]] = round(totals.get(m["part"], 0.0) + m["total"], 4)
        maximum += m["max"]
        counted_qids += m["qids"]
    overall = round(sum(totals.values()), 4)
    if any(abs(overall - b) <= 0.5 for b in boundary_marks):
        flags.append("boundary")
    return {
        "totals": {**{(k or "all"): v for k, v in totals.items()}, "overall": overall, "max": maximum},
        "counted_qids": counted_qids,
        "or_choices": or_choices,
        "flags": sorted(set(flags)),
    }

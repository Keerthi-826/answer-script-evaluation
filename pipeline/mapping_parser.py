"""Turn agent 1's output into structured question/answer items.

Two steps:

1. ``parse_question_paper``: read the question-paper OCR and build the *skeleton*:
   every question with a stable id (``A-c``, ``B-3b``, ``B-5``), its marks, its main
   question and the OR group it belongs to. The ids always include the part, because
   bare labels such as ``b)`` appear in Part A and in several Part B questions.
2. ``parse_mapping``: split the model's Markdown into entries and give each entry to
   the skeleton item whose *question text* it matches best. Matching on the text, not
   on the printed label, is what resolves the ambiguous ``b)`` labels.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from rapidfuzz import fuzz

NOT_FOUND = "ANSWER NOT FOUND"
MATCH_OK = 60.0  # below this a match is reported as uncertain
MATCH_MIN = 40.0  # below this the entry is placed by order instead

_PAGE_MARK = re.compile(r"^-{2,}.*PAGE\s*\d+.*-{2,}$", re.I)
_PART = re.compile(r"^\W*PART\s*[-–—:.]?\s*([A-Za-z])\b", re.I)
_UNIT = re.compile(r"^\W*UNIT\s*[-–—:.]?\s*([IVXivx]+|\d+)\b", re.I)
_OR = re.compile(r"^\W*OR\W*$", re.I)
_MAIN = re.compile(r"^(\d{1,2})\s*[.)]\s*(.*)$")
_SUB = re.compile(r"^\(?([a-hA-H])\)\s*(.*)$")
_MARKS = re.compile(
    r"[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)\s*[\)\]]\s*$", re.I
)
# Part header such as "5 × 2M = 10 Marks" or "5 x 2 = 10": count × marks-each = total.
_PART_RULE = re.compile(
    r"(\d+)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?\s*=\s*(\d+(?:\.\d+)?)", re.I
)
_LEADING_LABEL =re.compile(r"^[\(\[]?\s*(?:\d{1,2}\s*[.)]\s*)?(?:[a-h]\s*\)\s*)?")


@dataclass
class QAItem:
    qid: str  # stable id, e.g. "A-c", "B-3b", "B-5"
    part: str  # "A" / "B" / "" when the paper has no parts
    number: str  # printed label, e.g. "c", "3b", "5"
    question: str
    answer: str = ""  # "" when ANSWER NOT FOUND
    max_marks: float | None = None
    main: str = ""  # main question, e.g. "B-3" for B-3a and B-3b
    or_group: str | None = None  # e.g. "B-UNIT-II" when main is one side of an OR
    match_score: float = 0.0  # 0-100; how sure the answer was placed on this question

    @property
    def attempted(self) -> bool:
        return bool(self.answer.strip())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["attempted"] = self.attempted
        return data


@dataclass
class ParseResult:
    items: list[QAItem]
    warnings: list[str] = field(default_factory=list)
    unmatched_entries: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "warnings": self.warnings,
            "unmatched_entries": self.unmatched_entries,
            "summary": exam_summary(self.items),
        }


# --------------------------------------------------------------------------- paper


# Trailing table columns printed after a question: "4M CO1 BL2" (marks, course outcome, Bloom
# level), sometimes repeated by the OCR, sometimes followed by stray asterisks.
_TAIL_ONE = r"(?:(?:\d+(?:\.\d+)?\s*M(?:arks?)?\s+)?CO\s*\d+(?:\s*,\s*CO\s*\d+)*\s*(?:BL\s*\d+)?)"
_TAIL = re.compile(rf"(?:\s+{_TAIL_ONE})+[\s*]*$", re.I)
_TAIL_MARKS = re.compile(r"(\d+(?:\.\d+)?)\s*M(?:arks?)?\s+CO", re.I)


def _extract_marks(text: str) -> tuple[str, float | None]:
    text = re.sub(r"[\s*]+$", "", text)
    match = _MARKS.search(text)
    if match:
        return text[: match.start()].strip(), float(match.group(1))
    tail = _TAIL.search(text)
    if tail:
        found = _TAIL_MARKS.search(tail.group(0))
        return text[: tail.start()].strip(), float(found.group(1)) if found else None
    return text.strip(), None


def parse_question_paper(text: str) -> list[QAItem]:
    """Build the question skeleton (answers empty) from the question-paper text."""
    part = ""
    unit: str | None = None
    main_no: str | None = None
    last_main: str | None = None  # id of the last registered main question
    or_pending: str | None = None  # main waiting for the question after an OR
    chains: list[list[str]] = []  # main ids linked by OR
    main_unit: dict[str, str | None] = {}
    cur: dict[str, Any] | None = None
    drafts: list[dict[str, Any]] = []
    header_open = False  # still inside a part's heading, before its first question
    part_rules: dict[str, list[float]] = {}  # per part: marks-each from the heading

    def note_rules(line: str) -> None:
        for count, each, total in _PART_RULE.findall(line):
            if abs(float(count) * float(each) - float(total)) < 1e-6:
                part_rules.setdefault(part, []).append(float(each))

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            question, marks = _extract_marks(" ".join(cur["lines"]))
            question = " ".join(question.split())
            if question or marks is not None:
                drafts.append(
                    {
                        "part": cur["part"],
                        "main_no": cur["main_no"],
                        "letter": cur["letter"],
                        "question": question,
                        "marks": marks,
                    }
                )
        cur = None

    def start(letter: str | None, first_line: str) -> None:
        nonlocal cur
        cur = {
            "part": part,
            "main_no": main_no,
            "letter": letter,
            "lines": [first_line] if first_line else [],
        }

    def register_main(number: str) -> None:
        nonlocal last_main, or_pending
        if part == "A":
            return  # Part A has no OR choices
        main_id = f"{part}-{number}" if part else number
        main_unit[main_id] = unit
        if or_pending is not None:
            for chain in chains:
                if or_pending in chain:
                    chain.append(main_id)
                    break
            else:
                chains.append([or_pending, main_id])
            or_pending = None
        else:
            chains.append([main_id])
        last_main = main_id

    for raw in text.splitlines():
        line = raw.strip()
        if not line or _PAGE_MARK.match(line):
            continue
        if len(line) < 80 and (m := _PART.match(line)):
            flush()
            part = m.group(1).upper()
            unit, main_no, last_main, or_pending = None, None, None, None
            header_open = True
            note_rules(line)
            continue
        if len(line) < 40 and (m := _UNIT.match(line)):
            flush()
            unit = m.group(1).upper()
            continue
        if _OR.match(line):
            flush()
            or_pending = last_main
            continue
        if header_open and cur is None and not _MAIN.match(line) and not _SUB.match(line):
            note_rules(line)
        if m := _MAIN.match(line):
            flush()
            header_open = False
            main_no = m.group(1)
            register_main(main_no)
            rest = m.group(2).strip()
            if sub := _SUB.match(rest):
                start(sub.group(1).lower(), sub.group(2).strip())
            else:
                start(None, rest)
            continue
        if m := _SUB.match(line):
            header_open = False
            if cur is not None and cur["letter"] is None:
                cur = None  # the main question was only a stem ("1." or "Answer:")
            else:
                flush()
            start(m.group(1).lower(), m.group(2).strip())
            continue
        if cur is not None:
            cur["lines"].append(line)
    flush()

    # OR groups: chains with more than one main question.
    group_of: dict[str, str] = {}
    used: set[str] = set()
    for index, chain in enumerate(chains, start=1):
        if len(chain) < 2:
            continue
        first_unit = main_unit.get(chain[0])
        letter = chain[0].split("-")[0] if "-" in chain[0] else ""
        base = (
            f"{letter}-UNIT-{first_unit}" if first_unit and letter else f"OR{index}"
        )
        name, k = base, 2
        while name in used:
            name, k = f"{base}-{k}", k + 1
        used.add(name)
        for main_id in chain:
            group_of[main_id] = name

    items: list[QAItem] = []
    for d in drafts:
        p, n, letter = d["part"], d["main_no"], d["letter"] or ""
        if p == "A":
            qid = f"A-{letter or n or ''}"
        elif p:
            qid = f"{p}-{n or ''}{letter}"
        else:
            qid = f"{n or ''}{letter}"
        if p == "A":
            main = qid
        elif n:
            main = f"{p}-{n}" if p else n
        else:
            main = qid
        marks = d["marks"]
        rules = set(part_rules.get(p, []))
        if marks is None and len(rules) == 1:
            marks = rules.pop()  # the part heading gives one marks-each value
        items.append(
            QAItem(
                qid=qid,
                part=p,
                number=f"{n or ''}{letter}" if p != "A" else (letter or n or ""),
                question=d["question"],
                max_marks=marks,
                main=main,
                or_group=group_of.get(main),
            )
        )
    return items


# --------------------------------------------------------------------------- mapping


_ENTRY_HEADER = re.compile(r"^[ \t]*#{1,4}[ \t]*Question\b(.*)$", re.I | re.M)
_ANSWER_MARK = re.compile(r"\*{0,2}\s*Answer\s*:\s*\*{0,2}", re.I)


def _clean_answer(answer: str) -> str:
    answer = re.sub(r"(?:\n\s*-{3,}\s*)+$", "", answer.strip()).strip()
    if re.fullmatch(r"\W*ANSWER\s+NOT\s+FOUND\W*", answer, re.I):
        return ""
    return answer


def split_entries(markdown: str) -> list[dict[str, str]]:
    """Split the Markdown into ``{label, question, answer}`` entries."""
    headers = list(_ENTRY_HEADER.finditer(markdown))
    entries = []
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(markdown)
        body = markdown[header.end() : end]
        label = re.sub(r"[\[\]*#:]", "", header.group(1)).strip()
        marker = _ANSWER_MARK.search(body)
        if marker:
            question, answer = body[: marker.start()], body[marker.end() :]
        else:
            question, answer = body, ""
        entries.append(
            {
                "label": label,
                "question": " ".join(question.split()),
                "answer": _clean_answer(answer),
            }
        )
    return entries


def _norm_text(text: str) -> str:
    text = _LEADING_LABEL.sub("", text.strip().lower())
    text = _MARKS.sub("", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _norm_label(label: str) -> str:
    label = re.sub(r"[^a-z0-9]", "", label.lower())
    return re.sub(r"^(question|q|part)+", "", label)


def _score(entry: dict[str, str], item: QAItem, after_last: bool) -> float:
    a, b = _norm_text(entry["question"]), _norm_text(item.question)
    if not a or not b:
        base = 0.0
    else:
        base = 0.5 * fuzz.token_set_ratio(a, b) + 0.5 * fuzz.ratio(a, b)
    label = _norm_label(entry["label"])
    if label and label in {item.number.lower(), (item.part + item.number).lower()}:
        base += 6
    if after_last:
        base += 3
    return base


def align(entries: list[dict[str, str]], skeleton: list[QAItem]) -> ParseResult:
    result = ParseResult(items=skeleton)
    used: set[int] = set()
    last = -1
    for entry in entries:
        candidates = [
            (_score(entry, item, i > last), i)
            for i, item in enumerate(skeleton)
            if i not in used
        ]
        if not candidates:
            result.unmatched_entries.append(entry)
            result.warnings.append(
                f"Extra entry {entry['label']!r} has no question left to match."
            )
            continue
        score, index = max(candidates)
        if score < MATCH_MIN:
            later = [i for i in range(last + 1, len(skeleton)) if i not in used]
            if not later:
                result.unmatched_entries.append(entry)
                result.warnings.append(
                    f"Entry {entry['label']!r} could not be matched to any question."
                )
                continue
            index = later[0]
        used.add(index)
        last = index
        item = skeleton[index]
        item.answer = entry["answer"]
        item.match_score = round(min(score, 100.0), 1)
        if item.match_score < MATCH_OK:
            result.warnings.append(
                f"{item.qid}: low-confidence match (score {item.match_score})."
            )
    for i, item in enumerate(skeleton):
        if i not in used:
            result.warnings.append(f"{item.qid}: no entry in the mapping output.")
    return result


def parse_mapping(markdown: str, question_text: str) -> ParseResult:
    """Parse agent 1's Markdown into ``QAItem`` s aligned to the question paper."""
    entries = split_entries(markdown)
    skeleton = parse_question_paper(question_text)
    if not skeleton:
        # The paper OCR had no recognisable structure: use the model's own entries.
        items = [
            QAItem(
                qid=_norm_label(e["label"]) or f"Q{i}",
                part="",
                number=_norm_label(e["label"]),
                question=e["question"],
                answer=e["answer"],
                main=_norm_label(e["label"]) or f"Q{i}",
                match_score=100.0,
            )
            for i, e in enumerate(entries, start=1)
        ]
        return ParseResult(
            items=items,
            warnings=["Could not read the question-paper structure; used the model's labels."],
        )
    return align(entries, skeleton)


# --------------------------------------------------------------------------- totals


def exam_summary(items: list[QAItem]) -> dict[str, Any]:
    """Countable marks per part. An OR group counts its best side once."""
    parts: dict[str, dict[str, Any]] = {}
    main_total: dict[str, float] = {}
    main_part: dict[str, str] = {}
    main_group: dict[str, str | None] = {}
    missing: list[str] = []
    for item in items:
        if item.max_marks is None:
            missing.append(item.qid)
        main_total[item.main] = main_total.get(item.main, 0.0) + (item.max_marks or 0.0)
        main_part[item.main] = item.part
        main_group[item.main] = item.or_group

    group_best: dict[str, float] = {}
    for main, total in main_total.items():
        group = main_group[main]
        if group:
            group_best[group] = max(group_best.get(group, 0.0), total)

    seen_groups: set[str] = set()
    for main, total in main_total.items():
        part = main_part[main]
        entry = parts.setdefault(part, {"questions": 0, "countable_marks": 0.0})
        group = main_group[main]
        if group:
            if group in seen_groups:
                continue
            seen_groups.add(group)
            entry["countable_marks"] += group_best[group]
        else:
            entry["countable_marks"] += total
    for item in items:
        parts[item.part]["questions"] += 1
    return {
        "parts": parts,
        "countable_total": sum(p["countable_marks"] for p in parts.values()),
        "missing_marks": missing,
        "or_groups": sorted({i.or_group for i in items if i.or_group}),
    }

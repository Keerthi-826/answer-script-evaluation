"""Agent 3a: build a marking rubric for each question, once per exam.

The teacher's key is authoritative. Qwen3-4B only *structures* it (which points are
required, which are "any N of these"); code then validates everything the model said:
accepted items must really occur in the key, marks are allocated and summed by code,
and evidence ids must be ones that retrieval returned. If the model's output cannot be
repaired, a rule-based rubric built straight from the key text is used instead.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from rapidfuzz import fuzz

from pipeline import llm, storage
from pipeline.mapping_parser import QAItem, exam_summary, parse_question_paper

from .key_parser import Alignment, KeyBlock, align_key, parse_key, read_key_text

PROMPT_VERSION = "rubric-v1"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
MAX_NEW_TOKENS = 700
NUM_CTX = 6144
EVIDENCE_TOKENS = 1200
EVIDENCE_CHARS = 900  # per passage shown to the model
SUM_TOLERANCE = 0.01

RUBRIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "point": {"type": "string"},
                    "kind": {"type": "string", "enum": ["all", "any_n"]},
                    "n": {"type": "integer"},
                    "accepted": {"type": "array", "items": {"type": "string"}},
                    "alternatives_allowed": {"type": "boolean"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["point", "kind", "n", "accepted"],
            },
        }
    },
    "required": ["criteria"],
}


class RubricError(ValueError):
    """The model's criteria cannot be turned into a valid rubric."""


@dataclass
class Criterion:
    id: str
    kind: str  # "all" | "any_n"
    point: str
    n: int = 1  # items required (any_n); 1 for "all"
    marks_each: float = 0.0
    marks: float = 0.0  # total available for this criterion = n * marks_each
    accepted: list[str] = field(default_factory=list)
    alternatives_allowed: bool = False
    source_ids: list[str] = field(default_factory=list)


@dataclass
class Rubric:
    qid: str
    part: str
    question: str
    max_marks: float
    source: str  # "key" | "key-heuristic" | "textbook" | "none"
    criteria: list[Criterion] = field(default_factory=list)
    key_label: str = ""
    key_text: str = ""
    alignment_score: float = 0.0
    flags: list[str] = field(default_factory=list)
    reference: list[dict[str, Any]] = field(default_factory=list)
    prompt_version: str = PROMPT_VERSION
    model: str = ""
    edited: bool = False

    @property
    def needs_review(self) -> bool:
        return bool(self.flags) or self.source != "key"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["needs_review"] = self.needs_review
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rubric":
        data = {k: v for k, v in data.items() if k != "needs_review"}
        data["criteria"] = [Criterion(**c) for c in data.get("criteria", [])]
        return cls(**data)


# --------------------------------------------------------------------------- helpers

_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def asked_count(question: str) -> int | None:
    """How many items the question asks for ("any two", "at least three"), if stated."""
    q = question.lower()
    m = re.search(r"\b(?:any|at least|atleast)\s+(one|two|three|four|five|six|\d)\b", q)
    if m:
        word = m.group(1)
        return _NUMBER_WORDS.get(word) or int(word)
    return None


def appears_in(item: str, text: str) -> bool:
    item, text = item.lower().strip(), text.lower()
    if not item:
        return False
    if item in text:
        return True
    return len(item) >= 4 and fuzz.partial_ratio(item, text) >= 85


def criteria_cap(max_marks: float) -> int:
    """A 2-mark question gets 1-2 criteria and a 4-mark question 2-4 (at most one per mark)."""
    return max(2, int(max_marks))


def allocate_marks(criteria: list[Criterion], max_marks: float) -> None:
    """Split the question's marks equally over the scoring points ("units").

    An ``all`` criterion is one unit; ``any_n`` is ``n`` units. Totals always add up to
    ``max_marks``; the final per-question score is rounded to 0.5 later, by scoring.
    """
    units = sum(c.n for c in criteria)
    if units < 1:
        raise RubricError("no scoring points")
    each = round(max_marks / units, 4)
    for c in criteria:
        c.marks_each = each
        c.marks = round(each * c.n, 4)
    drift = round(max_marks - sum(c.marks for c in criteria), 4)
    if drift and criteria:  # absorb rounding in the last criterion
        criteria[-1].marks = round(criteria[-1].marks + drift, 4)


def check_marks(criteria: list[Criterion], max_marks: float) -> None:
    total = sum(c.marks for c in criteria)
    if abs(total - max_marks) > SUM_TOLERANCE:
        raise RubricError(f"criteria marks add up to {total}, not {max_marks}")


_LIST_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-•*])\s*(.+)$")
_MENTION = re.compile(r"^\s*(?:mention|list|name|state|enumerate|give)\b", re.I)
MAX_NAME_WORDS = 8  # an "item name" longer than this is a sentence, not a name


def _item_name(text: str) -> str:
    head = text.split(":", 1)[0].strip()
    return head if 0 < len(head.split()) <= 6 else " ".join(text.split()[:5])


def key_lists(key_text: str) -> list[list[str]]:
    """The key's numbered/bulleted lists, each as item names. A non-list line ends a list."""
    lists: list[list[str]] = []
    current: list[str] = []
    for line in key_text.splitlines():
        if not line.strip():
            continue
        m = _LIST_ITEM.match(line)
        if m:
            name = _item_name(m.group(1))
            if name.lower() not in {n.lower() for n in current}:
                current.append(name)
        elif current:
            lists.append(current)
            current = []
    if current:
        lists.append(current)
    return lists


def key_list_names(key_text: str) -> list[str]:
    """All list item names in the key, in order."""
    return [name for group in key_lists(key_text) for name in group]


def _same_item(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    return a == b or a in b or b in a or fuzz.ratio(a, b) >= 80


def repair_lists(criteria: list[Criterion], key_text: str, flags: list[str]) -> list[Criterion]:
    """Fix what a small model gets wrong about "any N of these" lists.

    * an accepted "name" that is really a sentence -> the criterion is a plain ``all`` point;
    * a list the model cut short is completed from the key's own list;
    * one list split over several criteria is merged back into a single ``any_n``.
    """
    groups = key_lists(key_text)
    fixed: list[Criterion] = []
    for c in criteria:
        if c.kind == "any_n" and any(len(a.split()) > MAX_NAME_WORDS for a in c.accepted):
            c.kind, c.n, c.accepted, c.alternatives_allowed, c.source_ids = "all", 1, [], False, []
            flags.append("list_not_names")
        elif c.kind == "any_n":
            # Complete the list from the ONE key list these items came from (a key can
            # hold several lists, e.g. actors and use cases; they must stay separate).
            def overlap(group: list[str]) -> int:
                return sum(any(_same_item(a, n) for n in group) for a in c.accepted)

            best = max(groups, key=overlap, default=None)
            if best is not None and overlap(best) > 0:
                c.accepted = best[:12]  # the key's complete list, in the key's order
        fixed.append(c)
    merged: list[Criterion] = []
    for c in fixed:
        twin = next(
            (m for m in merged if c.kind == "any_n" and m.kind == "any_n" and m.accepted == c.accepted),
            None,
        )
        if twin:
            twin.n = min(len(twin.accepted), twin.n + c.n)
            twin.alternatives_allowed = twin.alternatives_allowed or c.alternatives_allowed
            twin.source_ids = sorted(set(twin.source_ids) | set(c.source_ids))
            twin.point = "Gives and explains the required items from the key's list"
            flags.append("merged_split_list")
        else:
            merged.append(c)
    return merged


def merge_surplus(criteria: list[Criterion], cap: int, flags: list[str]) -> list[Criterion]:
    """Too many criteria: join the last two plain points into one rather than rejecting."""
    while len(criteria) > cap:
        plain = [i for i, c in enumerate(criteria) if c.kind == "all"]
        if len(plain) < 2:
            break
        a, b = plain[-2], plain[-1]
        criteria[a].point = f"{criteria[a].point.rstrip('.')}; {criteria[b].point}"[:240]
        del criteria[b]
        flags.append("criteria_merged")
    return criteria


def simplify_mention_question(criteria: list[Criterion], question: str, flags: list[str]) -> list[Criterion]:
    """"Mention any two X" only asks for the items: drop extra "explain" criteria."""
    if _MENTION.match(question) and asked_count(question) is not None and any(c.kind == "any_n" for c in criteria):
        kept = [c for c in criteria if c.kind == "any_n"]
        if len(kept) < len(criteria):
            flags.append("simplified")
        return kept
    return criteria


def normalise_criteria(
    raw: list[dict[str, Any]],
    *,
    key_text: str,
    question: str,
    max_marks: float,
    evidence_ids: set[str] | None = None,
) -> tuple[list[Criterion], list[str]]:
    """Validate and repair model output. Raises ``RubricError`` if it cannot be repaired."""
    evidence_ids = evidence_ids or set()
    flags: list[str] = []
    asked = asked_count(question)
    criteria: list[Criterion] = []
    for item in raw:
        point = " ".join(str(item.get("point", "")).split())
        if not point:
            continue
        kind = "any_n" if item.get("kind") == "any_n" else "all"
        accepted: list[str] = []
        for name in item.get("accepted") or []:
            name = " ".join(str(name).split())
            if name and appears_in(name, key_text) and name.lower() not in {a.lower() for a in accepted}:
                accepted.append(name)
        if len(accepted) < len(item.get("accepted") or []):
            flags.append("dropped_unsupported_items")  # the model listed items not in the key
        n = 1
        if kind == "any_n":
            try:
                n = max(1, int(item.get("n") or 1))
            except (TypeError, ValueError):
                n = 1
            if asked is not None:
                n = asked  # the question states how many ("any two"), which beats the model
            else:
                flags.append("n_inferred")  # the question does not say how many are needed
            if len(accepted) < n:
                if accepted:
                    n = len(accepted)
                    flags.append("n_reduced")
                else:
                    kind, n = "all", 1
        source_ids = [i for i in item.get("source_ids") or [] if i in evidence_ids]
        criteria.append(
            Criterion(
                id="",
                kind=kind,
                point=point[:240],
                n=n,
                accepted=accepted[:12] if kind == "any_n" else [],
                # An "any N" question is open-ended: other correct items are allowed when the
                # textbook (checked again at grading time) supports them. Otherwise the model
                # must have named supporting passages itself.
                alternatives_allowed=kind == "any_n"
                and (asked is not None or (bool(item.get("alternatives_allowed")) and bool(source_ids))),
                source_ids=source_ids if kind == "any_n" else [],
            )
        )
    if not criteria:
        raise RubricError("no usable criteria")
    criteria = repair_lists(criteria, key_text, flags)
    criteria = simplify_mention_question(criteria, question, flags)
    criteria = merge_surplus(criteria, criteria_cap(max_marks), flags)
    if len(criteria) > criteria_cap(max_marks):
        raise RubricError(f"{len(criteria)} criteria for {max_marks} marks")
    units = sum(c.n for c in criteria)
    if units > 2 * max_marks:
        raise RubricError(f"{units} scoring points for {max_marks} marks")
    for index, c in enumerate(criteria, start=1):
        c.id = f"c{index}"
    allocate_marks(criteria, max_marks)
    check_marks(criteria, max_marks)
    return criteria, sorted(set(flags))


# --------------------------------------------------------------------------- fallback

def heuristic_criteria(key_text: str, question: str, max_marks: float) -> tuple[list[Criterion], list[str]]:
    """Rule-based rubric straight from the key text (used when the model's output is unusable)."""
    answer = key_text.strip()
    lead_lines: list[str] = []
    items: list[str] = []
    for line in answer.splitlines():
        m = _LIST_ITEM.match(line)
        if m:
            items.append(m.group(1).strip())
        elif not items and line.strip():
            lead_lines.append(line.strip())
    lead = " ".join(lead_lines)
    lead_sentence = re.split(r"(?<=[.!?])\s+", lead)[0] if lead else ""
    is_intro = lead_sentence.rstrip().endswith(":") or not lead_sentence
    cap = criteria_cap(max_marks)
    asked = asked_count(question)
    flags = ["rule_based"]
    criteria: list[Criterion] = []

    if items:
        names = [_item_name(t) for t in items]
        if not is_intro and lead_sentence:
            criteria.append(Criterion("", "all", lead_sentence[:240]))
        room = cap - len(criteria)
        if asked is not None:
            n = min(asked, len(names))
            criteria.append(Criterion("", "any_n", "Gives the required items from the key's list", n=n, accepted=names[:12]))
        elif len(items) <= room:
            criteria += [Criterion("", "all", t[:240]) for t in items]
        else:
            # No count in the question: expect as many listed items as the marks can
            # fairly be split over (at least 0.5 mark each); the teacher can lower it.
            n = max(1, min(len(names), int(2 * max_marks) - len(criteria)))
            criteria.append(Criterion("", "any_n", "Covers the points listed in the key", n=n, accepted=names[:12]))
            flags.append("n_inferred")
    else:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(answer.split())) if len(s.split()) >= 3]
        criteria = [Criterion("", "all", s[:240]) for s in sentences[:cap]]
    if not criteria:
        raise RubricError("the key text has no usable content")
    for index, c in enumerate(criteria[:cap], start=1):
        c.id = f"c{index}"
    criteria = criteria[:cap]
    while sum(c.n for c in criteria) > 2 * max_marks and len(criteria) > 1:
        criteria.pop()
    allocate_marks(criteria, max_marks)
    check_marks(criteria, max_marks)
    return criteria, flags


# --------------------------------------------------------------------------- prompt

_EXAMPLE = """EXAMPLE
QUESTION (4 marks): What is a Feasibility Study? Explain its major types.
MODEL ANSWER: A Feasibility Study determines whether a project is practical before resources are committed. Major types: 1. Technical Feasibility: ... 2. Economic Feasibility: ... 3. Operational Feasibility: ... 4. Legal Feasibility: ... 5. Schedule Feasibility: ...
OUTPUT: {"criteria": [{"point": "Defines a feasibility study as deciding whether a project is practical and worthwhile before committing resources", "kind": "all", "n": 1, "accepted": [], "alternatives_allowed": false, "source_ids": []}, {"point": "Explains the types of feasibility", "kind": "any_n", "n": 3, "accepted": ["Technical", "Economic", "Operational", "Legal", "Schedule"], "alternatives_allowed": false, "source_ids": []}]}
"""


def format_evidence(hits: list[Any]) -> str:
    return "\n".join(f"[{h.chunk.id}] {h.chunk.text[:EVIDENCE_CHARS]}" for h in hits) or "(none)"


def rubric_prompt(question: str, max_marks: float, key_text: str, evidence_text: str) -> str:
    cap = criteria_cap(max_marks)
    marks = f"{max_marks:g}"
    if key_text:
        source = f"MODEL ANSWER FROM THE TEACHER'S KEY:\n<<<\n{key_text.strip()}\n>>>"
        authority = "Every criterion must come from the model answer. Do not add points it does not contain."
    else:
        source = "There is no teacher's key for this question. Use the textbook passages."
        authority = "Every criterion must come from the textbook passages."
    return f"""You convert a model answer into a marking rubric for ONE exam question. You do not grade anyone.

{_EXAMPLE}
NOW THE REAL TASK
QUESTION ({marks} marks): {question}
{source}

TEXTBOOK PASSAGES (each starts with its id in brackets):
{evidence_text}

Rules:
- {authority}
- Use kind "all" for a point every good answer must contain (a definition, an explanation, a required diagram element). Set n = 1 and accepted = [].
- Use kind "any_n" when the question asks for "any N" items, or the key lists several examples and only some are needed. Put the listed names in "accepted", copied exactly from the model answer, and set "n" to how many the student must give (the number the question asks for).
- NEVER split one list across several criteria: a list of items is ONE "any_n" criterion holding the whole list. Names must be short (1-4 words), not sentences.
- If the question only asks the student to mention/list/name items, use a single "any_n" criterion and nothing else.
- At most {cap} criteria. "point" is one short sentence saying what the student must show.
- Set "alternatives_allowed" to true only when the textbook passages show other correct items than the model answer lists; then list those passage ids in "source_ids". Otherwise false and [].
Return JSON only."""


# --------------------------------------------------------------------------- building

LLMCall = Callable[[str, dict[str, Any]], dict[str, Any]]


def default_llm_call(model: str, ollama_url: str) -> LLMCall:
    def call(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        return llm.generate_json(prompt, schema, model, ollama_url, MAX_NEW_TOKENS, num_ctx=NUM_CTX)

    return call


def build_rubric(
    item: QAItem,
    block: KeyBlock | None,
    alignment: Alignment | None,
    hits: list[Any],
    llm_call: LLMCall | None,
    model: str = "",
) -> Rubric:
    key_text = block.answer if block else ""
    max_marks = float(item.max_marks or 0)
    rubric = Rubric(
        qid=item.qid,
        part=item.part,
        question=item.question,
        max_marks=max_marks,
        source="key" if block else "textbook",
        key_label=block.label if block else "",
        key_text=key_text,
        alignment_score=alignment.score if alignment else 0.0,
        reference=[
            {"id": h.chunk.id, "source": h.chunk.source, "cosine": round(h.cosine, 3)} for h in hits
        ],
        model=model,
    )
    if alignment and alignment.needs_confirmation:
        rubric.flags.append("alignment_unconfirmed")
    if max_marks <= 0:
        rubric.source = "none"
        rubric.flags.append("no_marks")
        return rubric
    if not key_text and not hits:
        rubric.source = "none"
        rubric.flags.append("no_key_no_evidence")
        return rubric

    evidence_ids = {h.chunk.id for h in hits}
    if llm_call is not None:
        try:
            raw = llm_call(rubric_prompt(item.question, max_marks, key_text, format_evidence(hits)), RUBRIC_SCHEMA)
            rubric.criteria, flags = normalise_criteria(
                raw.get("criteria", []),
                key_text=key_text or " ".join(h.chunk.text for h in hits),
                question=item.question,
                max_marks=max_marks,
                evidence_ids=evidence_ids,
            )
            rubric.flags += flags
            return rubric
        except (RubricError, llm.LLMError) as exc:
            rubric.flags.append(f"model_output_rejected: {exc}"[:120])
    if key_text:
        rubric.criteria, flags = heuristic_criteria(key_text, item.question, max_marks)
        rubric.source = "key-heuristic"
        rubric.flags += flags
    else:
        rubric.source = "none"
        rubric.flags.append("no_rubric")
    return rubric


def load_rubrics(exam_id: str, base: Path | None = None) -> dict[str, Any]:
    path = storage.exam_dir(exam_id, base) / "rubrics.json"
    return storage.load_json(path) if path.exists() else {}


def save_rubrics(exam_id: str, payload: dict[str, Any], base: Path | None = None) -> None:
    storage.save_json(storage.exam_dir(exam_id, base) / "rubrics.json", payload)


def build_rubrics(
    exam_id: str,
    items: list[QAItem],
    key_text: str,
    *,
    kb: Any | None = None,
    llm_call: LLMCall | None = None,
    model: str = "",
    kb_id: str = "",
    only: set[str] | None = None,
    force: bool = False,
    base: Path | None = None,
    progress: Callable[[Rubric, int, int], None] | None = None,
) -> dict[str, Any]:
    """Build (or resume building) the rubrics for an exam and save them after every question."""
    blocks = parse_key(key_text)
    alignments = align_key(blocks, items)
    by_qid = {a.qid: (b, a) for b, a in zip(blocks, alignments) if a.qid}
    done = {r["qid"]: r for r in load_rubrics(exam_id, base).get("rubrics", [])}
    payload: dict[str, Any] = {
        "exam_id": exam_id,
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "kb_id": kb_id,
        "summary": exam_summary(items),
        "alignment": [a.to_dict() for a in alignments],
        "unaligned_key_blocks": [b.label for b, a in zip(blocks, alignments) if not a.qid],
        "rubrics": [],
    }
    todo = [i for i in items if not only or i.qid in only]
    for position, item in enumerate(todo, start=1):
        previous = done.get(item.qid)
        if previous and (previous.get("edited") or not force):
            rubric = Rubric.from_dict(previous)  # resume; a teacher's edits are never overwritten
        else:
            block, alignment = by_qid.get(item.qid, (None, None))
            hits = kb.search(item.question, 5, budget_tokens=EVIDENCE_TOKENS) if kb else []
            rubric = build_rubric(item, block, alignment, hits, llm_call, model)
        done[item.qid] = rubric.to_dict()
        payload["rubrics"] = [done[i.qid] for i in items if i.qid in done]
        save_rubrics(exam_id, payload, base)
        if progress:
            progress(rubric, position, len(todo))
    return payload


# --------------------------------------------------------------------------- editing


def update_rubric(exam_id: str, qid: str, criteria: list[dict[str, Any]], base: Path | None = None) -> Rubric:
    """Replace a question's criteria with the teacher's edit, validating the marks."""
    payload = load_rubrics(exam_id, base)
    for index, data in enumerate(payload.get("rubrics", [])):
        if data["qid"] == qid:
            rubric = Rubric.from_dict(data)
            new = []
            for n, c in enumerate(criteria, start=1):
                kind = c.get("kind", "all")
                count = int(c.get("n", 1)) if kind == "any_n" else 1
                each = float(c.get("marks_each", c.get("marks", 0)) if kind == "any_n" else c.get("marks", 0))
                if kind == "any_n" and "marks_each" not in c:
                    each = float(c.get("marks", 0)) / max(1, count)
                if each < 0 or count < 1:
                    raise RubricError("marks and n must be positive")
                new.append(
                    Criterion(
                        id=c.get("id") or f"c{n}",
                        kind=kind,
                        point=str(c.get("point", "")).strip(),
                        n=count,
                        marks_each=round(each, 4),
                        marks=round(each * count, 4),
                        accepted=[str(a) for a in c.get("accepted", [])],
                        alternatives_allowed=bool(c.get("alternatives_allowed", False)),
                        source_ids=[str(s) for s in c.get("source_ids", [])],
                    )
                )
            if not new or any(not c.point for c in new):
                raise RubricError("every criterion needs a point")
            check_marks(new, rubric.max_marks)
            rubric.criteria, rubric.edited = new, True
            rubric.flags = [f for f in rubric.flags if f != "alignment_unconfirmed"]
            payload["rubrics"][index] = rubric.to_dict()
            save_rubrics(exam_id, payload, base)
            return rubric
    raise KeyError(qid)


# --------------------------------------------------------------------------- CLI


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build rubrics from a question paper and a key.")
    parser.add_argument("--questions", required=True, help="question paper text file")
    parser.add_argument("--key", required=True, help="teacher's key (.txt or text PDF)")
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    parser.add_argument("--no-kb", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--heuristic-only", action="store_true", help="skip the model")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    question_text = Path(args.questions).read_text(encoding="utf-8")
    items = parse_question_paper(question_text)
    exam_id = storage.exam_id_for(question_text)
    storage.save_json(
        storage.exam_dir(exam_id) / "questions.json",
        {
            "exam_id": exam_id,
            "questions": [
                {k: getattr(i, k) for k in ("qid", "part", "number", "question", "max_marks", "main", "or_group")}
                for i in items
            ],
            "summary": exam_summary(items),
        },
    )
    kb = None
    if not args.no_kb:
        from pipeline.retrieval.search import KnowledgeBase

        kb = KnowledgeBase(args.kb, ollama_url=args.ollama_url)
    started = time.time()

    def show(rubric: Rubric, position: int, total: int) -> None:
        marker = " (review)" if rubric.needs_review else ""
        parts = "; ".join(
            f"{c.kind}{c.n if c.kind == 'any_n' else ''}={c.marks:g}" for c in rubric.criteria
        )
        print(f"[{position}/{total}] {rubric.qid:5} {rubric.source:13} {rubric.max_marks:g}M  {parts}{marker}"
              f"  {','.join(rubric.flags)}  ({time.time() - started:.0f}s)", flush=True)

    payload = build_rubrics(
        exam_id,
        items,
        read_key_text(args.key),
        kb=kb,
        llm_call=None if args.heuristic_only else default_llm_call(args.model, args.ollama_url),
        model="" if args.heuristic_only else args.model,
        kb_id="" if args.no_kb else args.kb,
        only=set(args.only) if args.only else None,
        force=args.force,
        progress=show,
    )
    print(f"exam {exam_id}: {len(payload['rubrics'])} rubrics saved in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    _cli()

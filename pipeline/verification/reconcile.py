"""Agent 4, final step: compare the grader's mark with the verifier's and decide what needs a teacher.

Pure code. The grader's mark is never changed here unless a policy says so (default ``flag_only``) or a
teacher has made a decision; both are recorded next to the original, which is kept.
"""

from __future__ import annotations

from typing import Any

from pipeline.evaluation.scoring import round_half

from .select import UNSURE_FLAGS, VISUAL_FLAGS

AGREE_WITHIN = 0.5      # marks
DISPUTE_AT = 1.0        # marks; also anything above this share of the question's maximum
DISPUTE_SHARE = 0.25
POLICIES = ("flag_only", "mean", "higher")


def agreement(primary: float, verifier: float, max_marks: float) -> tuple[float, str]:
    delta = round(abs(primary - verifier), 4)
    if delta <= AGREE_WITHIN:
        return delta, "agree"
    if delta >= DISPUTE_AT or (max_marks and delta > DISPUTE_SHARE * max_marks):
        return delta, "disputed"
    return delta, "minor"


def review_priority(delta: float, max_marks: float, flags: set[str], mismatch: bool) -> float:
    """0..1: how soon a teacher should look. The size of the disagreement matters most."""
    size = min(1.0, (delta / max_marks) / 0.5) if max_marks else 0.0
    unsure = 1.0 if flags & UNSURE_FLAGS else 0.0
    visual = 1.0 if (flags & VISUAL_FLAGS or mismatch) else 0.0
    weight = min(1.0, max_marks / 8.0)
    return round(min(1.0, 0.55 * size + 0.2 * unsure + 0.1 * visual + 0.1 * weight + (0.25 if mismatch else 0.0)), 3)


def vision_mismatch(question: dict[str, Any], vision: dict[str, Any] | None) -> str | None:
    """The page image disagrees with the text heuristic about whether a diagram is drawn."""
    if not vision or not vision.get("checked") or vision.get("drawn") is None:
        return None
    if vision.get("awarded") is not None:  # the page image was scored: compare marks
        primary, seen = float(question["awarded"]), float(vision["awarded"])
        if agreement(primary, seen, float(question.get("max_marks") or 0))[1] == "disputed":
            return f"the page image changes the mark from {primary:g} to {seen:g}"
        return None
    flags = question.get("flags", [])
    credited = "diagram_credited" in flags
    if credited and not vision["drawn"]:
        return "diagram was credited but the page image shows none"
    if not credited and vision["drawn"] and "diagram_question" in flags:
        return "a diagram is drawn on the page but it was not credited"
    return None


def apply_policy(primary: float, verifier: float | None, status: str, policy: str) -> float:
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if verifier is None or status != "disputed" or policy == "flag_only":
        return primary
    return round_half((primary + verifier) / 2) if policy == "mean" else max(primary, verifier)


def reconcile_question(
    question: dict[str, Any], selection: dict[str, Any], regrade: dict[str, Any] | None,
    vision: dict[str, Any] | None, policy: str = "flag_only",
) -> dict[str, Any]:
    primary = float(question["awarded"])
    maximum = float(question.get("max_marks") or 0)
    flags = set(question.get("flags", []))
    reasons: list[str] = []
    verifier = float(regrade["awarded"]) if regrade and regrade.get("awarded") is not None else None
    if verifier is None:
        delta, status = 0.0, "not_checked"
    else:
        delta, status = agreement(primary, verifier, maximum)
        if status == "disputed":
            reasons.append(f"verifier gives {verifier:g}, grader gave {primary:g}")
    mismatch = vision_mismatch(question, vision)
    if mismatch:
        reasons.append(mismatch)
    needs_review = status == "disputed" or bool(mismatch)
    return {
        "qid": question["qid"], "selected_because": selection["reasons"], "audit": selection.get("audit", False),
        "regrade": regrade or {"checked": False}, "vision": vision or {"checked": False},
        "agreement": status, "primary_awarded": primary, "verifier_awarded": verifier, "delta": delta,
        "max_marks": maximum, "grader_flags": sorted(flags & (UNSURE_FLAGS | VISUAL_FLAGS)),
        "needs_review": needs_review,
        "review_priority": review_priority(delta, maximum, flags, bool(mismatch)) if needs_review else 0.0,
        "reasons": reasons,
        "final_awarded": apply_policy(primary, verifier, status, policy),
    }


def script_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    checked = [r for r in results if r["agreement"] != "not_checked"]
    weight = sum(r["max_marks"] for r in checked)
    good = sum(r["max_marks"] for r in checked if r["agreement"] in ("agree", "minor"))
    audits = [r for r in checked if r["audit"]]
    queue = sorted((r for r in results if r["needs_review"]), key=lambda r: -r["review_priority"])
    return {
        "checked": len(checked), "selected": len(results),
        "disputed": sum(r["agreement"] == "disputed" for r in checked),
        "confidence": round(good / weight, 3) if weight else None,
        "audit_error_rate": round(sum(r["agreement"] == "disputed" for r in audits) / len(audits), 3) if audits else None,
        "review_queue": [r["qid"] for r in queue],
    }

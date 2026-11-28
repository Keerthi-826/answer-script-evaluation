"""Measure retrieval quality against a small labelled set (Recall@k, low-evidence checks).

Run: python -m pipeline.retrieval.evaluate --kb se-sommerville9-ghezzi2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .search import DEFAULT_MIN_COSINE, KnowledgeBase

DEFAULT_SET = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "retrieval_eval.json"


def is_relevant(text: str, terms: list[str], min_terms: int) -> bool:
    lowered = text.lower()
    return sum(term in lowered for term in terms) >= min_terms


def evaluate(kb: KnowledgeBase, queries: list[dict], k: int = 5, min_cosine: float = DEFAULT_MIN_COSINE) -> dict:
    rows = []
    for item in queries:
        hits = kb.search(item["query"], k, min_cosine=min_cosine)
        relevant = [is_relevant(h.chunk.text, item["terms"], item["min_terms"]) for h in hits]
        rows.append(
            {
                "qid": item["qid"],
                "expect": item["expect"],
                "returned": len(hits),
                "relevant_in_topk": sum(relevant),
                "first_relevant_rank": next((i + 1 for i, r in enumerate(relevant) if r), None),
                "top_cosine": round(hits[0].cosine, 3) if hits else None,
                "sources": [h.chunk.source for h in hits],
            }
        )
    found = [r for r in rows if r["expect"] == "found"]
    none = [r for r in rows if r["expect"] == "none"]
    return {
        "k": k,
        "min_cosine": min_cosine,
        "recall_at_k": sum(r["relevant_in_topk"] > 0 for r in found) / max(1, len(found)),
        "mrr": sum(1 / r["first_relevant_rank"] for r in found if r["first_relevant_rank"]) / max(1, len(found)),
        "key_only_with_no_relevant_hit": sum(r["relevant_in_topk"] == 0 for r in none),
        "key_only_total": len(none),
        "rows": rows,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on a labelled set.")
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    parser.add_argument("--set", default=str(DEFAULT_SET))
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-cosine", type=float, default=DEFAULT_MIN_COSINE)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    queries = json.loads(Path(args.set).read_text(encoding="utf-8"))["queries"]
    result = evaluate(KnowledgeBase(args.kb), queries, args.k, args.min_cosine)
    print(f"{'qid':5} {'expect':6} {'ret':>3} {'rel@k':>5} {'rank':>4} {'topcos':>6}  top sources")
    for r in result["rows"]:
        print(f"{r['qid']:5} {r['expect']:6} {r['returned']:>3} {r['relevant_in_topk']:>5} "
              f"{str(r['first_relevant_rank'] or '-'):>4} {str(r['top_cosine'] or '-'):>6}  "
              + ("; ".join(r["sources"][:3]) if args.verbose else ""))
    print(f"\nRecall@{result['k']} = {result['recall_at_k']:.2f}   MRR = {result['mrr']:.2f}   "
          f"key-only with no relevant hit: {result['key_only_with_no_relevant_hit']}/{result['key_only_total']}")


if __name__ == "__main__":
    _cli()

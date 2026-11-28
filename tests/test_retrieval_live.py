"""Checks against the real knowledge base. Skipped when it hasn't been built or Ollama is down."""

import json
from pathlib import Path

import pytest
import requests

from pipeline import storage
from pipeline.retrieval import evaluate
from pipeline.retrieval.search import KnowledgeBase

KB_ID = "se-sommerville9-ghezzi2"


def _available() -> bool:
    if not (storage.DATA_DIR / "kb" / KB_ID / "manifest.json").exists():
        return False
    try:
        requests.get("http://localhost:11434/api/tags", timeout=2).raise_for_status()
    except requests.RequestException:
        return False
    return True


pytestmark = pytest.mark.skipif(not _available(), reason="knowledge base not built or Ollama not running")


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(KB_ID)


def test_manifest_lists_both_books(kb):
    books = {b["book_id"]: b for b in kb.manifest["books"]}
    assert set(books) == {"som9", "ghz2"} and kb.manifest["dimensions"] == 1024
    assert books["som9"]["chunks"] > 800 and books["ghz2"]["chunks"] > 700


def test_recall_and_rank_on_the_sample_paper(kb):
    queries = json.loads(evaluate.DEFAULT_SET.read_text(encoding="utf-8"))["queries"]
    result = evaluate.evaluate(kb, queries)
    assert result["recall_at_k"] >= 0.9, result["rows"]
    assert result["mrr"] >= 0.7
    assert result["key_only_with_no_relevant_hit"] == result["key_only_total"]


@pytest.mark.parametrize("query", [
    "Explain photosynthesis in plants.",
    "What is the capital of France?",
    "Write an SQL query to join two tables.",
])
def test_off_topic_questions_have_no_evidence(kb, query):
    assert kb.search(query, 5) == []


def test_citations_name_the_book_section_and_page(kb):
    hits = kb.search("What is a Feasibility Study? Explain its major types.", 5)
    sources = " ".join(h.chunk.source for h in hits)
    assert "Ghezzi et al. 2e" in sources and "391" in sources
    assert all(h.chunk.source.split(",")[0] in {"Sommerville 9e", "Ghezzi et al. 2e"} for h in hits)


def test_both_books_contribute(kb):
    books = {h.chunk.book for q in ["What is the Software Crisis?", "Explain Agile Scrum."] for h in kb.search(q, 5)}
    assert books == {"som9", "ghz2"}

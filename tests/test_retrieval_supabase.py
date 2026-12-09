import numpy as np
import pytest

from pipeline.retrieval import search, supabase_store
from pipeline.retrieval.chunking import Chunk
from pipeline.retrieval.chunking import chunk_blocks
from pipeline.retrieval.structure import Block, SommervilleProfile


def make_chunk(chunk_id, text):
    return Chunk(
        id=chunk_id,
        book="som9",
        cite="Sommerville 9e",
        chapter=1,
        chapter_title="Introduction",
        section="1.1",
        section_title="Overview",
        path="Introduction > 1.1 Overview",
        kind="body",
        page_start=1,
        page_end=1,
        text=text,
    )


def test_enabled_requires_explicit_supabase_configuration(monkeypatch):
    monkeypatch.delenv("KB_STORAGE", raising=False)
    assert not supabase_store.enabled()
    monkeypatch.setenv("KB_STORAGE", "supabase")
    assert supabase_store.enabled()
    monkeypatch.setenv("KB_STORAGE", "unknown")
    with pytest.raises(ValueError, match="KB_STORAGE"):
        supabase_store.enabled()


def test_repeated_section_page_gets_unique_chunk_ids():
    text = " ".join(["software"] * 30)
    blocks = [
        Block(
            book_id="som9",
            chapter=1,
            chapter_title="Introduction",
            section="1.1",
            section_title=title,
            path=f"Introduction > 1.1 {title}",
            kind="body",
            page=3,
            lines=[text],
        )
        for title in ("Overview", "OVERVIEW")
    ]

    chunks = chunk_blocks(blocks, SommervilleProfile())

    assert len(chunks) == 2
    assert len({chunk.id for chunk in chunks}) == 2


def test_supabase_search_uses_hnsw_and_preserves_hybrid_reranking(monkeypatch):
    chunks = [
        make_chunk("som9-1", "functional requirements define system services"),
        make_chunk("som9-2", "waterfall model has separate development phases"),
        make_chunk("som9-3", "database records store account information"),
    ]
    vectors = np.zeros((3, supabase_store.EMBEDDING_DIMENSIONS), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 2] = 1.0
    monkeypatch.setenv("KB_STORAGE", "supabase")
    monkeypatch.setattr(
        supabase_store,
        "load_kb",
        lambda kb_id: (
            {"kb_id": kb_id, "chunks": 3, "embedding_model": "bge-m3"},
            chunks,
            "active-build",
        ),
    )
    dense_calls = []
    vector_calls = []

    def fake_dense_search(kb_id, build_id, query_vector, match_count, books=None):
        dense_calls.append((kb_id, build_id, match_count, books))
        return [
            {
                "chunk_id": "som9-1",
                "embedding": vectors[0],
                "similarity": 0.8,
            }
        ]

    def fake_load_vectors(kb_id, build_id, chunk_ids):
        vector_calls.append((kb_id, build_id, chunk_ids))
        return {"som9-2": vectors[1]}

    monkeypatch.setattr(supabase_store, "search_dense", fake_dense_search)
    monkeypatch.setattr(supabase_store, "load_vectors", fake_load_vectors)
    monkeypatch.setattr(
        "pipeline.retrieval.search.llm.embed",
        lambda texts, *args, **kwargs: np.asarray([[0.0, 1.0] + [0.0] * 1022], dtype=np.float32),
    )

    kb = search.KnowledgeBase("test-kb")
    hits = kb.search("waterfall development", k=2, min_cosine=0.0)

    assert kb.vectors is None
    assert {hit.chunk.id for hit in hits} == {"som9-1", "som9-2"}
    assert next(hit for hit in hits if hit.chunk.id == "som9-2").sparse_rank == 1
    assert dense_calls == [("test-kb", "active-build", search.POOL_SIZE, None)]
    assert vector_calls == [("test-kb", "active-build", ["som9-2"])]


def test_find_pdf_supports_files_in_data_root_and_current_sommerville_name(
    tmp_path, monkeypatch
):
    from pipeline import storage
    from pipeline.retrieval import index

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pdf = data_dir / "Software Engineering (9th Edition) by Ian Sommerville.pdf"
    pdf.write_bytes(b"test")
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)

    assert index.find_pdf("Ian-Sommerville*.pdf") == pdf

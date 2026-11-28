import re
import zlib

import fitz
import numpy as np
import pytest

from pipeline import llm
from pipeline.retrieval import extract, index, search
from pipeline.retrieval.chunking import Chunk

DIM = 128


def fake_embed(texts, model="bge-m3", ollama_url="", **kwargs):
    """Hashed bag-of-words vectors: texts sharing words are similar."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[a-z]+", text.lower()):
            out[row, zlib.crc32(token.encode()) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def make_chunk(i, text, section="4.1", book="som9", chapter=4, kind="body"):
    return Chunk(
        id=f"{book}:ch{chapter}:{section}:p{i}:c1", book=book, cite="Sommerville 9e",
        chapter=chapter, chapter_title="Requirements", section=section,
        section_title="t", path=f"Requirements > {section} t", kind=kind,
        page_start=i, page_end=i, text=text,
    )


TEXTS = [
    "functional requirements describe what the system should do services provided",
    "non functional requirements constrain performance reliability and security of the system",
    "the waterfall model has separate phases specification design implementation testing",
    "scrum sprint backlog daily meeting agile incremental delivery of working software",
    "class diagrams show classes attributes operations and associations between classes",
    "use case actor interaction system boundary include extend relationships",
    "software testing unit testing component testing system testing defects",
    "project cost estimation algorithmic model effort schedule staffing",
]


@pytest.fixture()
def kb(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "embed", fake_embed)
    chunks = [make_chunk(i, t, section=f"{i + 1}.1", chapter=i + 1) for i, t in enumerate(TEXTS)]
    chunks.append(make_chunk(20, TEXTS[0], section="4.9", book="ghz2"))  # near-duplicate in book 2
    vectors = fake_embed([c.embed_text for c in chunks])
    folder = index.kb_dir("test-kb", tmp_path)
    index.write_kb(folder, "test-kb", chunks, vectors, [])
    return search.KnowledgeBase("test-kb", base=tmp_path)


def test_tokenize_drops_stopwords_and_stems():
    assert index.tokenize("The requirements of the systems were estimated") == [
        "requirement", "system", "estimat",
    ]
    assert index.tokenize("Belady's anomaly, TLB") == ["belady", "anomaly", "tlb"]


def test_load_roundtrip(kb):
    assert len(kb.chunks) == 9 and kb.index.ntotal == 9
    assert kb.manifest["chunks"] == 9 and kb.manifest["embedding_model"] == "bge-m3"


def test_hybrid_finds_the_right_chunk(kb):
    hits = kb.search("what is the waterfall model", k=3, min_cosine=0.0)
    assert hits[0].chunk.text == TEXTS[2]
    assert hits[0].dense_rank == 1 and hits[0].sparse_rank == 1
    hits = kb.search("scrum sprints", k=3, min_cosine=0.0)
    assert hits[0].chunk.text == TEXTS[3]


def test_bm25_rescues_an_exact_term_the_dense_ranker_misses(kb):
    qv = fake_embed(["zzz unrelated words"])[0]  # dense vector useless for this query
    hits = kb.search("backlog", k=3, min_cosine=-1.0, query_vector=qv)
    assert hits[0].chunk.text == TEXTS[3] and hits[0].sparse_rank == 1


def test_threshold_gives_no_hits_for_off_topic_queries(kb):
    assert kb.search("quantum chromodynamics lattice", k=5, min_cosine=0.35) == []
    assert kb.search("waterfall model", k=5, min_cosine=0.35)


def test_mmr_demotes_a_near_duplicate(kb):
    plain = kb.search("functional requirements services", k=3, min_cosine=0.0, mmr_lambda=1.0)
    diverse = kb.search("functional requirements services", k=3, min_cosine=0.0, mmr_lambda=0.3)
    assert {h.chunk.book for h in plain[:2]} == {"som9", "ghz2"}  # both copies rank first
    assert diverse[0].chunk.text == TEXTS[0]
    assert diverse[1].chunk.text != TEXTS[0]  # second pick is a different passage


def test_book_filter(kb):
    hits = kb.search("functional requirements", k=5, min_cosine=0.0, books={"ghz2"})
    assert hits and {h.chunk.book for h in hits} == {"ghz2"}


def test_budget_keeps_whole_chunks(kb):
    hits = kb.search("system requirements testing", k=5, min_cosine=0.0)
    assert len(hits) >= 3
    one = len(hits[0].chunk.text.split()) * search.WORD_TO_TOKEN
    kept = search.trim_to_budget(hits, int(one * 2.5))
    assert 1 <= len(kept) <= 2 and kept == hits[: len(kept)]
    assert search.trim_to_budget(hits, 1) == hits[:1]  # always at least one


def test_hit_dict_has_the_contract_fields(kb):
    d = kb.search("waterfall", k=1, min_cosine=0.0)[0].to_dict()
    assert {"id", "text", "source", "score"} <= set(d) and d["source"].startswith("Sommerville 9e")


# ------------------------------------------------------------------ embeddings cache


def test_embedding_cache_resumes_without_reembedding(tmp_path, monkeypatch):
    calls = []

    def counting(texts, *a, **k):
        calls.append(len(texts))
        return fake_embed(texts)

    monkeypatch.setattr(llm, "embed", counting)
    chunks = [make_chunk(i, f"text number {i} about requirements") for i in range(10)]
    cache = index.EmbeddingCache(tmp_path, "bge-m3")
    first = index.embed_chunks(chunks[:6], cache, "", batch_size=4)
    assert sum(calls) == 6
    cache2 = index.EmbeddingCache(tmp_path, "bge-m3")  # fresh object, reads the disk cache
    all_vectors = index.embed_chunks(chunks, cache2, "", batch_size=4)
    assert sum(calls) == 10  # only the 4 new chunks were embedded
    assert np.allclose(all_vectors[:6], first)
    assert index.EmbeddingCache(tmp_path, "other-model").vectors == {}


# ------------------------------------------------------------------ OCR cache


def image_only_pdf(path, pages=3):
    doc = fitz.open()
    for n in range(pages):
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 60, 60), False)
        pix.set_rect(pix.irect, (200 + n,))
        page.insert_image(page.rect, pixmap=pix)
    doc.save(path)
    doc.close()


def text_pdf(path):
    doc = fitz.open()
    for n in range(2):
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(50, 50, 550, 700), " ".join(f"word{n}_{i}" for i in range(80)), fontsize=11
        )
    doc.save(path)
    doc.close()


def test_text_pdf_is_read_without_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "_ocr_image", lambda image: pytest.fail("OCR must not run"))
    pdf = tmp_path / "t.pdf"
    text_pdf(pdf)
    pages = extract.extract_pages(pdf, "t", base=tmp_path)
    assert [p.pdf_page for p in pages] == [1, 2] and "word1_5" in pages[1].text


def test_scanned_pdf_is_ocrd_once_and_cached(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(extract, "find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(extract, "_ocr_image", lambda image: calls.append(1) or f"ocr text {len(calls)}")
    pdf = tmp_path / "s.pdf"
    image_only_pdf(pdf)
    first = extract.extract_pages(pdf, "s", base=tmp_path, workers=2)
    assert len(calls) == 3 and all(p.text.startswith("ocr text") for p in first)
    again = extract.extract_pages(pdf, "s", base=tmp_path, workers=2)
    assert len(calls) == 3  # served from pages.jsonl
    assert [p.text for p in again] == [p.text for p in first]


def test_interrupted_ocr_resumes_with_only_the_missing_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "find_tesseract", lambda: "tesseract")
    pdf = tmp_path / "s.pdf"
    image_only_pdf(pdf)
    digest = extract.pdf_hash(pdf)
    cache = extract.book_dir("s", tmp_path) / "pages.jsonl"
    cache.write_text(
        '{"pdf_hash": "%s", "pdf_page": 1, "text": "page one cached"}\n{"pdf_hash": "%s", "pdf_pa'
        % (digest, digest),  # second line is half-written
        encoding="utf-8",
    )
    seen = []
    monkeypatch.setattr(extract, "_ocr_image", lambda image: seen.append(1) or "fresh")
    pages = extract.extract_pages(pdf, "s", base=tmp_path, workers=1)
    assert len(seen) == 2 and pages[0].text == "page one cached" and pages[2].text == "fresh"


def test_cache_for_a_different_pdf_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(extract, "_ocr_image", lambda image: "new")
    pdf = tmp_path / "s.pdf"
    image_only_pdf(pdf)
    cache = extract.book_dir("s", tmp_path) / "pages.jsonl"
    cache.write_text('{"pdf_hash": "someotherpdf", "pdf_page": 1, "text": "stale"}\n', encoding="utf-8")
    assert extract.extract_pages(pdf, "s", base=tmp_path, workers=1)[0].text == "new"

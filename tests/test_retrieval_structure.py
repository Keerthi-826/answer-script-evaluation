from pipeline.retrieval.chunking import CHUNK_WORDS, OVERLAP_WORDS, chunk_blocks
from pipeline.retrieval.extract import PageText
from pipeline.retrieval.structure import (
    SommervilleProfile,
    clean_chars,
    join_lines,
    structure_book,
)

LOREM = "Requirements describe the services that the system provides. " * 6  # 60 words


def page(n, *lines):
    return PageText(n, "\n".join(lines))


def profile():
    p = SommervilleProfile()
    p.body_pages = (1, 100)
    return p


PAGES = [
    page(1, "Requirements", "4", "Objectives", "The objectives of this chapter are to", "I understand things;",
         "Contents", "4.1 Functional requirements", "4.2 The requirements document",
         "Requirements engineering is the process of establishing needs.", *[LOREM] * 1),
    page(2, "90", "Chapter 4 I Requirements engineering",
         "4.1 Functional requirements",
         "Functional requirements describe what the system should do.", LOREM,
         "4.1.1", "User requirements",
         "User requirements are written in natural lan-", "guage for customers.", LOREM),
    page(3, "4.1 I Functional requirements", "91",
         "More text about the requirements specification process continues here.", LOREM,
         "4.2 The requirements document", LOREM),
    page(4, "92", "Chapter 4 I Key points", "KEY POINTS", "I", "Requirements state what the system does.",
         "I", "A good requirements document is complete and consistent.", LOREM,
         "FURTHER RE ADING", "Some book. A good practical book.",
         "E XERCISES", "4.1. Explain why requirements change.", "REFERENCES", "Beck, K. (1999)."),
    page(5, "Testing", "5", "Objectives", "Objective text", "Contents", "5.1 Unit testing",
         "Testing is the process of finding defects before delivery.", LOREM,
         "5.1 Unit testing", "Unit tests exercise single components.", LOREM),
]


def blocks():
    return structure_book(PAGES, profile())


def test_chapters_and_sections_are_found():
    b = blocks()
    assert {x.chapter for x in b} == {4, 5}
    assert {x.chapter_title for x in b} == {"Requirements", "Testing"}
    sections = {x.section for x in b}
    assert {"intro", "4.1", "4.1.1", "4.2", "key-points", "5.1"} <= sections


def test_running_headers_and_page_numbers_removed_and_printed_page_used():
    b = blocks()
    text = " ".join(" ".join(x.lines) for x in b)
    assert "Chapter 4 I" not in text and "4.1 I Functional" not in text
    sec = next(x for x in b if x.section == "4.1")
    assert sec.page == 90  # printed page read from the running header


def test_split_number_and_title_heading_and_hyphen_rejoin():
    b = blocks()
    sub = next(x for x in b if x.section == "4.1.1")
    assert sub.section_title == "User requirements"
    assert sub.path == "Requirements > 4.1 Functional requirements > 4.1.1 User requirements"
    assert "natural language for customers" in join_lines(sub.lines)


def test_contents_box_and_objectives_are_not_kept_and_intro_is():
    b = blocks()
    intro = next(x for x in b if x.chapter == 4 and x.section == "intro")
    assert intro.kind == "summary" and intro.path == "Requirements > Introduction"
    text = " ".join(" ".join(x.lines) for x in b)
    assert "The objectives of this chapter" not in text
    assert "4.2 The requirements document" not in " ".join(intro.lines)


def test_key_points_kept_but_exercises_references_further_reading_dropped():
    b = blocks()
    key = [x for x in b if x.section == "key-points"]
    assert key and all(x.kind == "summary" for x in key)
    assert key[0].path == "Requirements > Key points"  # not the previous section
    text = " ".join(" ".join(x.lines) for x in b)
    assert "A good requirements document is complete" in text
    for dropped in ("Some book", "Explain why requirements change", "Beck, K."):
        assert dropped not in text
    assert "I" not in [line for x in key for line in x.lines]  # bullet glyph removed


def test_skip_ends_at_the_next_chapter():
    b = blocks()
    assert any(x.chapter == 5 and x.section == "5.1" for x in b)


def test_clean_chars():
    assert clean_chars("Boehm�s model") == "Boehm's model"
    assert clean_chars("it’s “fine”") == "it's \"fine\""


def test_chunking_sizes_overlap_ids_and_pages():
    big = ["word%d" % i for i in range(1000)]
    p = SommervilleProfile()
    p.body_pages = (1, 100)
    pages = [
        page(1, "Requirements", "4", "Objectives", "x", "Contents", "4.1 Intro heading"),
        page(2, "90", "4.1 Functional requirements", " ".join(big[:500])),
        page(3, "91", " ".join(big[500:])),
    ]
    chunks = chunk_blocks(structure_book(pages, p), p)
    sizes = [len(c.text.split()) for c in chunks]
    assert all(s <= CHUNK_WORDS + 100 for s in sizes) and sum(sizes) >= 1000
    assert chunks[1].text.split()[0] == chunks[0].text.split()[CHUNK_WORDS - OVERLAP_WORDS]
    assert chunks[0].page_start == 90 and chunks[-1].page_end == 91
    assert chunks[0].id == "som9:ch4:4.1:p90:c1"
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].source == "Sommerville 9e, §4.1, p. 90"
    assert any(c.source == "Sommerville 9e, §4.1, pp. 90-91" for c in chunks)
    assert chunks[0].embed_text.startswith("Requirements > 4.1 Functional requirements: ")


def test_tiny_sections_are_dropped_and_tail_is_merged():
    p = profile()
    chunks = chunk_blocks(blocks(), p)
    assert all(len(c.text.split()) >= 25 for c in chunks)

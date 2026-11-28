from pipeline.retrieval.chunking import chunk_blocks
from pipeline.retrieval.extract import PageText
from pipeline.retrieval.structure import GhezziProfile, join_lines, structure_book

SENT = "Software qualities such as reliability and maintainability matter to every user of the system. "
BODY = SENT * 5  # 70 words


def page(n, *paragraphs):
    return PageText(n, "\n\n".join(paragraphs))


TOC = page(8, "Chapter 2 Software: Its Nature and Qualities\nChapter 7, The Software Production Process | . B85")

PAGES = [
    TOC,
    page(23, "c HA PTER 1",
         "Software Engineering: ,\n�APreview == qadeer. sss",
         'DN: cn=Qadeer Ahmed, o=PIEAS,\nou=DCIS,\nemail=qadeer: ahmed89@gmajl. com',
         BODY),
    page(24, "2\n1.1\nChapter 1 Software Engineeriftg: A Preview", BODY + "\n1.1 SOFTWARE ENGINEERING IS A FIELD\n" + BODY),
    page(25, "LL\nSection 1.2 A Shortened History of Software Engineering 3",
         BODY, "1.2.1. Early history\n" + BODY),
    page(26, "4 Chapter 1 Software Engineering: A Preview", BODY,
         "Exercises",
         "1.1 Define software engineering and compare it with programming in detail please.",
         "1.2 Why are software qualities important for large software systems that last?",
         "1.3 SOMETHING IN CAPITALS IS A SECTION HEADING NOT AN EXERCISE\n" + BODY),
    page(27, "Section 1.3 Something in Capitals 5", "More text under the capitals heading. " + BODY,
         "FURTHER EXERCISES", "1.9 Do this exercise at the end of the chapter.",
         "HINTS AND SKETCHY SOLUTIONS", "1.9 The hint for the exercise at the end."),
    page(28, "CHAPTE R 2", "Software: Its", BODY, "2.1 THE TOPIC OF THE CHAPTER\n" + BODY),
]


def profile():
    p = GhezziProfile()
    p.body_pages = (23, 100)
    return p


def blocks():
    return structure_book(PAGES, profile())


def text_of(bs):
    return " ".join(join_lines(b.lines) for b in bs)


def test_chapter_openers_survive_ocr_garbling_and_titles_come_from_the_contents():
    bs = blocks()
    assert {b.chapter for b in bs} == {1, 2}
    assert next(b for b in bs if b.chapter == 2).chapter_title == "Software: Its Nature and Qualities"
    assert next(b for b in bs if b.chapter == 1).chapter_title == "Chapter 1"  # not in this mini TOC


def test_watermark_title_debris_and_running_headers_are_dropped():
    t = text_of(blocks())
    for junk in ("Qadeer", "PIEAS", "gmajl", "�APreview", "Chapter 1 Software", "Section 1.2 A Shortened"):
        assert junk not in t


def test_printed_page_uses_the_offset():
    bs = blocks()
    assert next(b for b in bs if b.chapter == 1 and b.page == 1)  # PDF 23 -> book p. 1
    assert max(b.page for b in bs if b.chapter == 1) == 5  # PDF 27


def test_inline_exercises_are_dropped_but_following_section_heading_is_kept():
    bs = blocks()
    t = text_of(bs)
    assert "Define software engineering and compare" not in t
    assert "Why are software qualities important for large" not in t
    sec = next(b for b in bs if b.section == "1.3")
    assert sec.section_title == "SOMETHING IN CAPITALS IS A SECTION HEADING NOT AN EXERCISE"
    assert "More text under the capitals heading" in text_of([b for b in bs if b.section == "1.3"])


def test_end_of_chapter_matter_is_skipped_until_the_next_chapter():
    t = text_of(blocks())
    assert "exercise at the end of the chapter" not in t and "hint for the exercise" not in t
    assert any(b.chapter == 2 and b.section == "2.1" for b in blocks())


def test_sections_from_inline_headings_and_running_header_context():
    bs = blocks()
    sections = {b.section for b in bs if b.chapter == 1}
    assert {"intro", "1.1", "1.2", "1.2.1", "1.3"} <= sections
    sub = next(b for b in bs if b.section == "1.2.1")
    assert sub.path.startswith("Chapter 1 > 1.2 A Shortened History of Software Engineering > 1.2.1 Early history")


def test_chunk_ids_and_citation():
    p = profile()
    chunks = chunk_blocks(blocks(), p)
    c = next(c for c in chunks if c.section == "1.2.1")
    assert c.id.startswith("ghz2:ch1:1.2.1:p3:") and c.source == "Ghezzi et al. 2e, §1.2.1, pp. 3-4"


def test_cross_references_and_stray_words_are_not_chapter_openers():
    pages = [
        TOC,
        page(23, "c HA PTER 1", BODY),
        page(24, "Chapter 6", "Verification is covered later in the book. " + BODY),
        page(25, "chapter.", "Classify the changes in the earlier section. " + BODY),
        page(26, "ron H APTER 8 ;", "Software Engineering Tools", BODY),  # digit misread, still chapter 2
    ]
    bs = structure_book(pages, profile())
    assert [b.chapter for b in bs] == [1, 1, 1, 2]
    assert "Verification is covered later" in text_of(bs)


def test_margin_section_numbers_and_headers_after_blank_lines_are_dropped():
    pages = [
        TOC,
        page(23, "CHAPTER 1", BODY),
        PageText(24, "7.3\n\n7.3.1\n\n_ Section 7.3. The Main Activities of Software Production 391\n\n" + BODY),
    ]
    bs = structure_book(pages, profile())
    t = text_of(bs)
    assert "7.3.1" not in t and "Main Activities" not in t.split(BODY[:20])[0]
    assert any(b.section == "7.3" and b.section_title == "The Main Activities of Software Production" for b in bs)

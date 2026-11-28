"""Turn page text into section-tagged blocks, using a per-book profile.

A profile knows one book's layout: which lines are running headers, where chapters
start, what a heading looks like, and which end-of-chapter parts to keep (*Key points*)
or drop (*Exercises*, *References*, ...). ``structure_book`` walks the pages and tags
every kept line with ``chapter > section`` and the printed page number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .extract import PageText

KIND_BODY = "body"
KIND_SUMMARY = "summary"  # chapter introduction and key points


@dataclass
class Block:
    book_id: str
    chapter: int
    chapter_title: str
    section: str  # "4.1", "4.1.2", "intro", "key-points"
    section_title: str
    path: str  # "Requirements engineering > 4.1 Functional ..."
    kind: str
    page: int  # printed page number
    lines: list[str] = field(default_factory=list)


_HEADING_INLINE = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?\s+([A-Z][^\n]{2,90})$")
_HEADING_NUMBER_ONLY = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?$")


def clean_chars(text: str) -> str:
    """Fix common extraction artefacts (replacement characters, odd spaces)."""
    text = re.sub(r"(?<=\w)�(?=\w)", "'", text)  # "Boehm�s" -> "Boehm's"
    text = text.replace("�", "")
    text = text.replace("­", "").replace("\xa0", " ")
    text = text.translate(
        {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2022: "-"}
    )
    return re.sub(r"[ \t]+", " ", text)


def join_lines(lines: list[str]) -> str:
    """Join hard-wrapped lines, rejoining words hyphenated across a line break."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not out:
            out = line
        elif len(out) > 2 and out.endswith("-") and out[-2].isalpha() and line[0].islower():
            out = out[:-1] + line
        else:
            out += " " + line
    return out


class BookProfile:
    """Layout rules for one book. Subclass and override."""

    book_id = ""
    cite = ""  # "Sommerville 9e"
    title = ""
    page_offset = 0  # printed page = pdf page - offset
    body_pages: tuple[int, int] = (1, 10**6)  # inclusive, in PDF pages

    after_chapter_mode = "objectives"  # "objectives" skips to a contents box; "intro" keeps text

    def prepare(self, pages: list[PageText]) -> list[PageText]:
        """Whole-book pre-pass (e.g. drop inline exercises). Default: unchanged."""
        return pages

    def page_context(self, lines: list[str]) -> tuple[str, str] | None:
        """(section number, title) read from a running header, if the book has one."""
        return None

    def printed_page(self, lines: list[str], pdf_page: int) -> int:
        return pdf_page - self.page_offset

    def clean(self, lines: list[str]) -> list[str]:
        return [clean_chars(line) for line in lines]

    def chapter_start(self, lines: list[str]) -> tuple[int, str, int] | None:
        """(chapter number, title, index of the first line after the title block)."""
        return None

    def heading(self, lines: list[str], i: int) -> tuple[str, str, int] | None:
        """(number, title, lines consumed) if lines[i] starts a numbered heading."""
        m = _HEADING_INLINE.match(lines[i])
        if m and not m.group(2).rstrip().endswith((".", ",", ";")):
            return m.group(1), m.group(2).strip(), 1
        m = _HEADING_NUMBER_ONLY.match(lines[i])
        if m and i + 1 < len(lines):
            title = lines[i + 1].strip()
            if title[:1].isupper() and 2 < len(title) <= 90 and not title.endswith((".", ",")):
                return m.group(1), title, 2
        return None

    def marker(self, line: str) -> str | None:
        """'keypoints' to keep a summary box, 'skip' to drop up to the next chapter."""
        return None

    def toc_entry(self, line: str) -> bool:
        """True for a line of a chapter's table-of-contents box."""
        return bool(_HEADING_INLINE.match(line))


def structure_book(pages: list[PageText], profile: BookProfile) -> list[Block]:
    first, last = profile.body_pages
    pages = profile.prepare(pages)
    blocks: list[Block] = []
    chapter, chapter_title = 0, ""
    stack: dict[int, tuple[str, str]] = {}  # level -> (number, title)
    mode = "skip"  # nothing is kept before the first chapter starts
    section, section_title, kind = "", "", KIND_BODY
    current: Block | None = None

    def path() -> str:
        parts = [chapter_title] if chapter_title else []
        if mode == "keypoints":
            parts.append("Key points")
        elif mode == "intro":
            parts.append("Introduction")
        else:
            parts += [f"{num} {title}" for _, (num, title) in sorted(stack.items())]
        return " > ".join(parts)

    def open_block(page: int) -> None:
        nonlocal current
        current = Block(
            book_id=profile.book_id,
            chapter=chapter,
            chapter_title=chapter_title,
            section=section,
            section_title=section_title,
            path=path(),
            kind=kind,
            page=page,
        )
        blocks.append(current)

    for page in pages:
        if not first <= page.pdf_page <= last:
            continue
        raw = page.text.splitlines()
        printed = profile.printed_page(raw, page.pdf_page)
        lines = [l.strip() for l in profile.clean(raw) if l.strip()]
        current = None  # a new block per page keeps page numbers exact
        if mode == "toc":  # a contents box never runs onto the next page
            mode, section, section_title, kind = "intro", "intro", "Introduction", KIND_SUMMARY

        context = profile.page_context([l.strip() for l in raw if l.strip()])
        start = profile.chapter_start(lines)
        if start:
            chapter, chapter_title, begin = start
            stack, mode = {}, profile.after_chapter_mode
            section, section_title, kind = "", "", KIND_BODY
            if mode == "intro":
                section, section_title, kind = "intro", "Introduction", KIND_SUMMARY
            lines = lines[begin:]
        elif context and mode in ("body", "intro", "keypoints"):
            number, title = context
            if stack.get(2, ("", ""))[0] != number:
                stack = {2: (number, title)}  # header names a new level-2 section
                mode, section, section_title, kind = "body", number, title, KIND_BODY

        i = 0
        while i < len(lines):
            line = lines[i]
            if mode == "objectives":
                if line == "Contents":
                    mode = "toc"
                i += 1
                continue
            if mode == "toc":
                if profile.toc_entry(line):
                    i += 1
                    continue
                mode, section, section_title, kind = "intro", "intro", "Introduction", KIND_SUMMARY
            marker = profile.marker(line)
            if marker == "keypoints":
                mode, section, section_title, kind = "keypoints", "key-points", "Key points", KIND_SUMMARY
                current = None
                i += 1
                continue
            if marker == "skip":
                mode, current = "skip", None
                i += 1
                continue
            if mode == "skip":
                i += 1
                continue
            heading = profile.heading(lines, i)
            if heading and mode in ("body", "intro", "keypoints"):
                number, title, used = heading
                level = number.count(".") + 1
                stack = {k: v for k, v in stack.items() if k < level}
                stack[level] = (number, title)
                mode, section, section_title, kind = "body", number, title, KIND_BODY
                current = None
                i += used
                continue
            if current is None:
                open_block(printed)
            assert current is not None
            current.lines.append(line)
            i += 1
    return [b for b in blocks if b.lines]


class SommervilleProfile(BookProfile):
    """Sommerville, Software Engineering, 9th edition (Pearson, 2011/2015)."""

    book_id = "som9"
    cite = "Sommerville 9e"
    title = "Software Engineering, 9th edition"
    page_offset = 17
    body_pages = (20, 749)  # chapter 1 opener .. last page before the glossary

    _running_header = re.compile(
        r"^(?:Chapter\s+\d+\s+I\s+.*|\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\s+I\s+.*)$"
    )
    _markers = {
        "KEYPOINTS": "keypoints",
        "FURTHERREADING": "skip",
        "WEBSITE": "skip",
        "EXERCISES": "skip",
        "REFERENCES": "skip",
    }

    def printed_page(self, lines: list[str], pdf_page: int) -> int:
        for line in lines[:3]:
            if line.strip().isdigit():
                return int(line.strip())
        return pdf_page - self.page_offset

    def clean(self, lines: list[str]) -> list[str]:
        out = []
        stripped = [l.strip() for l in lines]
        for index, line in enumerate(lines):
            text = stripped[index]
            is_chapter_number = text.isdigit() and "Objectives" in stripped[index + 1 : index + 2]
            if index < 3 and not is_chapter_number and (
                text.isdigit() or self._running_header.match(text)
            ):
                continue  # running header: page number and "Chapter N I Title"
            if text in ("I", "�", "�"):
                continue  # bullet glyph on a line of its own
            out.append(clean_chars(line))
        return out

    def chapter_start(self, lines: list[str]) -> tuple[int, str, int] | None:
        head = lines[:10]
        if "Objectives" not in head:
            return None
        at = head.index("Objectives")
        if at < 2 or not head[at - 1].isdigit():
            return None
        title = " ".join(head[: at - 1])
        return int(head[at - 1]), title, at

    def marker(self, line: str) -> str | None:
        return self._markers.get(line.replace(" ", ""))


class GhezziProfile(BookProfile):
    """Ghezzi, Jazayeri, Mandrioli, Fundamentals of Software Engineering, 2nd ed. (2003).

    The supplied PDF is a scan, so everything here has to tolerate OCR noise:
    garbled chapter openers ("c HA PTER 1"), watermark text, margin numbers that land
    away from their headings, and exercises printed inline inside sections.
    """

    book_id = "ghz2"
    cite = "Ghezzi et al. 2e"
    title = "Fundamentals of Software Engineering, 2nd edition"
    page_offset = 22
    body_pages = (23, 557)  # chapter 1 opener .. end of the epilogue (appendices follow)
    after_chapter_mode = "intro"

    # OCR garbles openers ("c HA PTER 1", "ron H APTER 8 ;"), and may misread the digit,
    # so the chapter number is only trusted when it is the next one in sequence.
    _chapter = re.compile(r"^[\W_]*(?:[a-z]{0,4}\s+)?c?\s*h\s*a\s*p\s*t\s*e\s*r[\W_]*(\d{0,2})[\W_]*$", re.I)
    _hdr_section = re.compile(r"^[\W_]*S\s?ection[\W_]{0,3}(\d{1,2})[.,]\s?(\d{1,2})[\W_]*(.*)$", re.I)
    _hdr_chapter = re.compile(r"^[\W_]*\d{0,3}[\W_]{0,3}Chapter[\W_]{0,3}\d{1,2}\W.{8,}$", re.I)
    _toc_chapter = re.compile(r"Chapter\W{0,2}(\d{1,2})\W{1,3}(.+?)[\s.:\W]*\d*$", re.I)
    _exercise_label = re.compile(r"^\W*Exercises?\W*$", re.I)
    _exercise_item = re.compile(r"^\W*\d{1,2}\.\d{1,3}(?!\.\d)[.:)]?\s+\S")
    _end_matter = re.compile(
        r"^(?:\d{1,2}\.\d{1,2}\.?\s+)?\W{0,3}(FURTHER EXERCISES|HINTS AND SKETCHY SOLUTIONS|"
        r"BIBLIOGRAPHIC NOTES)\W*$"
    )
    _watermark = re.compile(r"Qadeer|PIEAS|DCIS|gmajl|gmail|email\s*=|DN:\s*cn|Date:\s*20\d\d|c=US|ou=", re.I)

    def __init__(self) -> None:
        self.chapter_titles: dict[int, str] = {}
        self._last_chapter = 0

    @staticmethod
    def _tidy_title(title: str) -> str:
        """Drop dot leaders, page numbers and OCR debris after a contents-page title."""
        title = re.split(r"\s[|.]\s|\s[|.]$", title.strip())[0]
        words = title.split()
        while len(words) > 1 and (len(words[-1]) <= 2 or any(c.isdigit() for c in words[-1])):
            words.pop()
        return " ".join(words).strip(" .:-_|")

    # ---------------------------------------------------------------- pre-pass

    def prepare(self, pages: list[PageText]) -> list[PageText]:
        for page in pages:  # chapter titles come from the printed contents pages
            if 6 <= page.pdf_page <= 13:
                for line in page.text.splitlines():
                    m = self._toc_chapter.search(line.strip())
                    if m and len(m.group(2)) > 4:
                        self.chapter_titles.setdefault(int(m.group(1)), self._tidy_title(m.group(2)))
        self._last_chapter = 0
        out: list[PageText] = []
        in_exercises = False
        for page in pages:
            kept: list[str] = []
            for paragraph in re.split(r"\n\s*\n", page.text):
                text = paragraph.strip()
                if not text:
                    continue
                first = text.splitlines()[0].strip()
                if self._chapter.match(first):
                    in_exercises = False
                if self._exercise_label.match(first) and len(text) < 40:
                    in_exercises = True  # an "Exercises" label opens an inline exercise block
                    continue
                if in_exercises:
                    if self._exercise_item.match(first) and not self._shouty(first):
                        continue  # an exercise item
                    if self._is_running_header(first) or len(first) <= 4:
                        kept.append(text)  # header / page number: keep, still in exercises
                        continue
                    in_exercises = False  # real text again
                kept.append(text)
            out.append(PageText(page.pdf_page, "\n\n".join(kept)))
        return out

    @staticmethod
    def _shouty(line: str) -> bool:
        """True for ALL-CAPS section headings such as '6.4 VERIFICATION BASED ON ...'."""
        letters = [c for c in line if c.isalpha()]
        return len(letters) > 6 and sum(c.isupper() for c in letters) / len(letters) > 0.7

    def _is_running_header(self, line: str) -> bool:
        return bool(self._hdr_section.match(line) or self._hdr_chapter.match(line))

    # ---------------------------------------------------------------- per page

    def page_context(self, lines: list[str]) -> tuple[str, str] | None:
        for line in lines[:3]:
            m = self._hdr_section.match(line)
            if m:
                title = re.sub(r"[\s\W\d_]+$", "", m.group(3)).strip()
                return f"{m.group(1)}.{m.group(2)}", title or "Section"
        return None

    def clean(self, lines: list[str]) -> list[str]:
        out = []
        index = -1
        for line in lines:
            text = line.strip()
            if not text:
                continue
            index += 1  # position among non-empty lines
            if index < 4 and (
                self._is_running_header(text)
                or re.fullmatch(r"\W*(\d{1,3}|[ivxlc]{1,6})\W*", text, re.I)
            ):
                continue
            if re.fullmatch(r"[\W_]*\d{1,2}(?:\.\d{1,2}){1,3}[\W_]*", text):
                continue  # a section number from the margin, away from its heading
            if self._watermark.search(text):
                continue
            letters = sum(c.isalpha() for c in text)
            if len(text) >= 6 and letters / len(text) < 0.5:
                continue  # figure debris and scanner noise
            if sum(text.count(c) for c in "\ufffd|~_=") > 0.25 * len(text):
                continue
            out.append(clean_chars(text))
        return out

    def chapter_start(self, lines: list[str]) -> tuple[int, str, int] | None:
        for index, line in enumerate(lines[:4]):
            m = self._chapter.match(line)
            if not m:
                continue
            if re.fullmatch(r"Chapter\s*\d+\W*", line) or not re.search(r"[A-Z]{2}", line):
                continue  # a cross-reference or the word "chapter."; openers are ALL CAPS
            number = self._last_chapter + 1
            if m.group(1) and int(m.group(1)) == number:
                number = int(m.group(1))
            self._last_chapter = number
            title = self.chapter_titles.get(number, f"Chapter {number}")
            begin = index + 1
            for j in range(index + 1, min(len(lines), index + 12)):
                if len(lines[j].split()) >= 8:  # first real sentence, after title debris
                    begin = j
                    break
            else:
                begin = len(lines)
            return number, title, begin
        return None

    def heading(self, lines: list[str], i: int) -> tuple[str, str, int] | None:
        m = re.match(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^\n]{2,80})$", lines[i])
        if not m:
            return None
        title = m.group(2).strip()
        if title.endswith((".", ",", ";", ":")) or len(title.split()) > 12:
            return None
        if self._exercise_item.match(lines[i]) and not self._shouty(lines[i]):
            return None
        return m.group(1), title, 1

    def marker(self, line: str) -> str | None:
        return "skip" if self._end_matter.match(line.strip()) else None

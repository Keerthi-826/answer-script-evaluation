"""Section-aware chunking: about 300 words with a 50-word overlap, never across sections."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .structure import Block, BookProfile, join_lines

CHUNK_WORDS = 300
OVERLAP_WORDS = 50
MIN_TAIL_WORDS = 100  # a shorter final window is merged into the previous chunk
MIN_SECTION_WORDS = 25  # shorter sections carry no usable content


@dataclass
class Chunk:
    id: str
    book: str
    cite: str  # "Sommerville 9e"
    chapter: int
    chapter_title: str
    section: str
    section_title: str
    path: str
    kind: str  # "body" | "summary"
    page_start: int
    page_end: int
    text: str

    @property
    def embed_text(self) -> str:
        """Text that is embedded and indexed: the section path gives the context."""
        return f"{self.path}: {self.text}"

    @property
    def source(self) -> str:
        pages = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        if self.section == "key-points":
            where = f"Ch. {self.chapter} Key points"
        elif self.section == "intro":
            where = f"Ch. {self.chapter} introduction"
        else:
            where = f"§{self.section}"
        return f"{self.cite}, {where}, {pages}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


def _windows(total: int) -> list[tuple[int, int]]:
    if total <= CHUNK_WORDS + MIN_TAIL_WORDS:
        return [(0, total)]
    step = CHUNK_WORDS - OVERLAP_WORDS
    spans, start = [], 0
    while start < total:
        end = min(start + CHUNK_WORDS, total)
        spans.append((start, end))
        if end == total:
            break
        start += step
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < MIN_TAIL_WORDS:
        last = spans.pop()
        spans[-1] = (spans[-1][0], last[1])
    return spans


def chunk_blocks(blocks: list[Block], profile: BookProfile) -> list[Chunk]:
    chunks: list[Chunk] = []
    id_counts: dict[str, int] = {}
    i = 0
    while i < len(blocks):
        first = blocks[i]
        key = (first.chapter, first.section, first.kind, first.path)
        group = [first]
        i += 1
        while i < len(blocks) and (
            blocks[i].chapter,
            blocks[i].section,
            blocks[i].kind,
            blocks[i].path,
        ) == key:
            group.append(blocks[i])
            i += 1

        words: list[str] = []
        pages: list[int] = []
        for block in group:
            block_words = join_lines(block.lines).split()
            words.extend(block_words)
            pages.extend([block.page] * len(block_words))
        if len(words) < MIN_SECTION_WORDS:
            continue
        for n, (start, end) in enumerate(_windows(len(words)), start=1):
            page_start, page_end = pages[start], pages[end - 1]
            base_id = (
                f"{profile.book_id}:ch{first.chapter}:{first.section}:"
                f"p{page_start}:c{n}"
            )
            occurrence = id_counts.get(base_id, 0) + 1
            id_counts[base_id] = occurrence
            chunk_id = base_id if occurrence == 1 else f"{base_id}:dup{occurrence}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    book=profile.book_id,
                    cite=profile.cite,
                    chapter=first.chapter,
                    chapter_title=first.chapter_title,
                    section=first.section,
                    section_title=first.section_title,
                    path=first.path,
                    kind=first.kind,
                    page_start=page_start,
                    page_end=page_end,
                    text=" ".join(words[start:end]),
                )
            )
    return chunks

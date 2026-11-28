"""Page text extraction: PyMuPDF for text PDFs, Tesseract for scanned ones.

OCR is slow (about 4 s per page), so every page is appended to
``data/textbooks/<book_id>/pages.jsonl`` as soon as it is done. A re-run skips pages
already in that file, so an interrupted OCR resumes where it stopped and re-chunking
never repeats OCR.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fitz
import pytesseract
from PIL import Image

from pipeline import storage

OCR_DPI = 300
TEXT_PAGE_MIN_WORDS = 30  # a page with fewer words counts as "no text layer"
SCANNED_IF_TEXT_PAGES_BELOW = 0.5  # fraction of pages that must have text
_TESSERACT_DEFAULTS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]

Progress = Callable[[str, int, int], None]


@dataclass
class PageText:
    pdf_page: int  # 1-based page number in the PDF
    text: str


def find_tesseract() -> str:
    found = shutil.which("tesseract") or os.getenv("TESSERACT_CMD")
    if found:
        return found
    for candidate in _TESSERACT_DEFAULTS:
        if Path(candidate).exists():
            return candidate
    raise RuntimeError(
        "Tesseract is not installed. Install it with: "
        "winget install UB-Mannheim.TesseractOCR"
    )


def pdf_hash(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def book_dir(book_id: str, base: Path | None = None) -> Path:
    path = (base or storage.DATA_DIR) / "textbooks" / book_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_scanned(pdf: fitz.Document, sample: int = 40) -> bool:
    """True if too few sampled pages have a text layer."""
    total = len(pdf)
    if total == 0:
        return False
    step = max(1, total // sample)
    pages = range(0, total, step)
    with_text = sum(
        len(pdf[i].get_text().split()) >= TEXT_PAGE_MIN_WORDS for i in pages
    )
    return with_text / len(pages) < SCANNED_IF_TEXT_PAGES_BELOW


def _read_cache(cache: Path, digest: str) -> dict[int, str]:
    pages: dict[int, str] = {}
    if not cache.exists():
        return pages
    with cache.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written last line after an interrupted run
            if row.get("pdf_hash") == digest:
                pages[int(row["pdf_page"])] = row["text"]
    return pages


def _ocr_image(image: Image.Image) -> str:
    return pytesseract.image_to_string(image, lang="eng")


def extract_pages(
    pdf_path: Path,
    book_id: str,
    *,
    base: Path | None = None,
    workers: int = 4,
    force_ocr: bool | None = None,
    progress: Progress | None = None,
) -> list[PageText]:
    """Return the text of every page, using the on-disk cache where possible."""
    pdf_path = Path(pdf_path)
    digest = pdf_hash(pdf_path)
    cache = book_dir(book_id, base) / "pages.jsonl"
    cached = _read_cache(cache, digest)

    with fitz.open(pdf_path) as pdf:
        total = len(pdf)
        scanned = is_scanned(pdf) if force_ocr is None else force_ocr
        if not scanned:
            pages = []
            for i in range(total):
                pages.append(PageText(i + 1, pdf[i].get_text("text")))
                if progress and (i % 50 == 0 or i == total - 1):
                    progress("extract", i + 1, total)
            return pages

        # Scanned: OCR the missing pages in parallel, appending to the cache as we go.
        pytesseract.pytesseract.tesseract_cmd = find_tesseract()
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one thread per Tesseract
        todo = [n for n in range(1, total + 1) if n not in cached]
        lock = threading.Lock()
        done = total - len(todo)
        started = time.time()

        def work(number: int) -> tuple[int, str]:
            with lock:  # PyMuPDF documents are not thread-safe: render serially
                pix = pdf[number - 1].get_pixmap(dpi=OCR_DPI, colorspace=fitz.csGRAY)
                image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            return number, _ocr_image(image)

        with cache.open("a", encoding="utf-8") as out, ThreadPoolExecutor(
            max_workers=workers
        ) as pool:
            for number, text in pool.map(work, todo):
                cached[number] = text
                out.write(
                    json.dumps(
                        {"pdf_hash": digest, "pdf_page": number, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out.flush()
                done += 1
                if progress:
                    progress("ocr", done, total)
        elapsed = time.time() - started
        if todo and progress:
            progress("ocr_done", total, total)
            print(
                f"OCR of {len(todo)} pages took {elapsed / 60:.1f} min",
                file=sys.stderr,
            )
        return [PageText(n, cached[n]) for n in range(1, total + 1)]


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Extract (and OCR) a textbook PDF.")
    parser.add_argument("book_id")
    parser.add_argument("pdf")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    last = [0.0]

    def show(stage: str, done: int, total: int) -> None:
        if time.time() - last[0] > 20 or done == total:
            last[0] = time.time()
            print(f"[{stage}] {done}/{total}", flush=True)

    pages = extract_pages(Path(args.pdf), args.book_id, workers=args.workers, progress=show)
    words = sum(len(p.text.split()) for p in pages)
    print(f"done: {len(pages)} pages, {words} words", flush=True)


if __name__ == "__main__":
    _cli()

"""Build and load a knowledge base: chunks + FAISS (dense) + BM25 (sparse)."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from pipeline import llm, storage

from .chunking import Chunk, chunk_blocks
from .extract import extract_pages, pdf_hash
from .structure import BookProfile, GhezziProfile, SommervilleProfile, structure_book
from . import supabase_store

EMBED_MODEL = "bge-m3"
EMBED_SAVE_EVERY = 8  # batches between cache saves (so an interrupted build resumes)
Progress = Callable[[str, int, int], None]

PROFILES: dict[str, type[BookProfile]] = {
    SommervilleProfile.book_id: SommervilleProfile,
    GhezziProfile.book_id: GhezziProfile,
}

STOPWORDS = frozenset(
    "a an the and or of to in on for with by as at from is are was were be been being "
    "it its this that these those which who whom what when where why how not no do does "
    "did can could may might must shall should will would than then there their they "
    "them we you your i he she his her also such into about over under between any all "
    "each other some more most one two".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """A tiny suffix stripper so 'requirements' matches 'requirement'."""
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(t) for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS
    ]


def kb_dir(kb_id: str, base: Path | None = None) -> Path:
    path = (base or storage.DATA_DIR) / "kb" / storage._safe(kb_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- embed


class EmbeddingCache:
    """Embeddings keyed by the hash of the embedded text, saved to disk as we go."""

    def __init__(self, folder: Path, model: str) -> None:
        self.folder = folder
        self.model = model
        self.vectors: dict[str, np.ndarray] = {}
        self._load()

    @property
    def _files(self) -> tuple[Path, Path]:
        return self.folder / "embeddings.npy", self.folder / "embeddings.json"

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        matrix_file, keys_file = self._files
        if not (matrix_file.exists() and keys_file.exists()):
            return
        meta = json.loads(keys_file.read_text(encoding="utf-8"))
        if meta.get("model") != self.model:
            return
        matrix = np.load(matrix_file)
        self.vectors = dict(zip(meta["keys"], matrix))

    def save(self) -> None:
        if not self.vectors:
            return
        matrix_file, keys_file = self._files
        keys = list(self.vectors)
        np.save(matrix_file.with_suffix(".tmp.npy"), np.vstack([self.vectors[k] for k in keys]))
        matrix_file.with_suffix(".tmp.npy").replace(matrix_file)
        keys_file.write_text(json.dumps({"model": self.model, "keys": keys}), encoding="utf-8")


def embed_chunks(
    chunks: list[Chunk],
    cache: EmbeddingCache,
    ollama_url: str,
    progress: Progress | None = None,
    batch_size: int = 16,
) -> np.ndarray:
    texts = [c.embed_text for c in chunks]
    keys = [cache.key(t) for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache.vectors]
    done = len(texts) - len(missing)
    for n, start in enumerate(range(0, len(missing), batch_size), start=1):
        batch = missing[start : start + batch_size]
        vectors = llm.embed([texts[i] for i in batch], EMBED_MODEL, ollama_url, batch_size=batch_size)
        for i, vector in zip(batch, vectors):
            cache.vectors[keys[i]] = vector
        done += len(batch)
        if progress:
            progress("embed", done, len(texts))
        if n % EMBED_SAVE_EVERY == 0:
            cache.save()
    cache.save()
    return np.vstack([cache.vectors[k] for k in keys]).astype(np.float32)


# --------------------------------------------------------------------------- build


@dataclass
class BookSource:
    book_id: str
    pdf: Path


def build_kb(
    kb_id: str,
    sources: list[BookSource],
    *,
    ollama_url: str = "http://localhost:11434",
    base: Path | None = None,
    progress: Progress | None = None,
    ocr_workers: int = 4,
) -> dict:
    chunks: list[Chunk] = []
    books_info = []
    for source in sources:
        profile = PROFILES[source.book_id]()
        pages = extract_pages(source.pdf, source.book_id, base=base, workers=ocr_workers, progress=progress)
        blocks = structure_book(pages, profile)
        book_chunks = chunk_blocks(blocks, profile)
        chunks.extend(book_chunks)
        books_info.append(
            {
                "book_id": source.book_id,
                "cite": profile.cite,
                "title": profile.title,
                "file": source.pdf.name,
                "sha": pdf_hash(source.pdf),
                "pages": len(pages),
                "chunks": len(book_chunks),
            }
        )
        if progress:
            progress(f"chunked {source.book_id}", len(book_chunks), len(book_chunks))
    if not chunks:
        raise RuntimeError("No chunks were produced; check the textbook files.")

    # Shared by every knowledge base, so rebuilding or combining books never re-embeds.
    shared = (base or storage.DATA_DIR) / "textbooks" / "_embeddings"
    shared.mkdir(parents=True, exist_ok=True)
    cache = EmbeddingCache(shared, EMBED_MODEL)
    vectors = embed_chunks(chunks, cache, ollama_url, progress)

    if supabase_store.enabled():
        return supabase_store.store_kb(kb_id, chunks, vectors, books_info)

    folder = kb_dir(kb_id, base)
    return write_kb(folder, kb_id, chunks, vectors, books_info)


def write_kb(
    folder: Path,
    kb_id: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    books_info: list[dict],
) -> dict:
    """Write chunks, the FAISS index, the BM25 index and the manifest."""
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(folder / "faiss.index"))

    tokens = [tokenize(c.embed_text) for c in chunks]
    with (folder / "bm25.pkl").open("wb") as handle:
        pickle.dump({"bm25": BM25Okapi(tokens)}, handle)

    with (folder / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    manifest = {
        "kb_id": kb_id,
        "embedding_model": EMBED_MODEL,
        "dimensions": int(vectors.shape[1]),
        "chunk_words": 300,
        "overlap_words": 50,
        "chunks": len(chunks),
        "books": books_info,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    storage.save_json(folder / "manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- CLI

DEFAULT_KBS = {
    "se-sommerville9": [("som9", "Ian-Sommerville*.pdf")],
    "se-sommerville9-ghezzi2": [
        ("som9", "Ian-Sommerville*.pdf"),
        ("ghz2", "Carlo-Ghezzi*.pdf"),
    ],
}


def find_pdf(pattern: str) -> Path:
    root = Path(__file__).resolve().parents[2]
    patterns = [pattern]
    if pattern == "Ian-Sommerville*.pdf":
        patterns.append("*Sommerville*.pdf")
    folders = (
        storage.DATA_DIR / "textbooks",
        storage.DATA_DIR,
        root / "docs",
    )
    for candidate_pattern in patterns:
        for folder in folders:
            found = sorted(folder.glob(candidate_pattern))
            if found:
                return found[0]
    raise FileNotFoundError(
        f"No PDF matching {pattern!r} in data, data/textbooks, or docs"
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build a knowledge base.")
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    parser.add_argument("--books", nargs="*", help="only these book ids")
    args = parser.parse_args()
    wanted = DEFAULT_KBS[args.kb]
    if args.books:
        wanted = [w for w in wanted if w[0] in args.books]
    sources = [BookSource(book_id, find_pdf(pattern)) for book_id, pattern in wanted]

    last = [0.0]

    def show(stage: str, done: int, total: int) -> None:
        if time.time() - last[0] > 15 or done == total:
            last[0] = time.time()
            print(f"[{stage}] {done}/{total}", flush=True)

    started = time.time()
    manifest = build_kb(args.kb, sources, progress=show)
    print(json.dumps(manifest, indent=2))
    print(f"built in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    _cli()

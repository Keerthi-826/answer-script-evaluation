"""Hybrid search: local FAISS or Supabase HNSW, plus BM25, RRF, and MMR."""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from pipeline import llm, storage

from .chunking import Chunk
from .index import EMBED_MODEL, kb_dir, tokenize
from . import supabase_store

RRF_K = 60
DEFAULT_MIN_COSINE = 0.60  # calibrated: off-topic queries top out at 0.32-0.58, exam topics score 0.59-0.74
DEFAULT_MMR_LAMBDA = 0.7
POOL_SIZE = 20  # candidates taken from each of dense and sparse
WORD_TO_TOKEN = 1.35  # rough tokens per word, for the evidence budget


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused (RRF) score
    cosine: float  # dense similarity to the query
    dense_rank: int | None
    sparse_rank: int | None

    def to_dict(self) -> dict:
        return {
            "id": self.chunk.id,
            "text": self.chunk.text,
            "source": self.chunk.source,
            "section": self.chunk.path,
            "score": round(self.score, 5),
            "cosine": round(self.cosine, 3),
        }


class KnowledgeBase:
    def __init__(self, kb_id: str, base: Path | None = None, ollama_url: str = "http://localhost:11434") -> None:
        self.kb_id = kb_id
        self.ollama_url = ollama_url
        if supabase_store.enabled():
            self.manifest, self.chunks, self._build_id = supabase_store.load_kb(kb_id)
            self._supabase = True
            self._chunk_indices = {chunk.id: i for i, chunk in enumerate(self.chunks)}
            self.vectors = None
            self.index = None
            self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in self.chunks])
        else:
            import faiss

            folder = kb_dir(kb_id, base)
            self._supabase = False
            self.manifest = storage.load_json(folder / "manifest.json")
            with (folder / "chunks.jsonl").open(encoding="utf-8") as handle:
                self.chunks = [Chunk.from_dict(json.loads(line)) for line in handle]
            self.index = faiss.read_index(str(folder / "faiss.index"))
            self.vectors = self.index.reconstruct_n(0, self.index.ntotal)
            with (folder / "bm25.pkl").open("rb") as handle:
                self.bm25 = pickle.load(handle)["bm25"]

    # ------------------------------------------------------------------ search

    def embed_query(self, query: str) -> np.ndarray:
        return llm.embed([query], EMBED_MODEL, self.ollama_url)[0]

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        min_cosine: float = DEFAULT_MIN_COSINE,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
        budget_tokens: int | None = None,
        books: set[str] | None = None,
        query_vector: np.ndarray | None = None,
    ) -> list[Hit]:
        qv = self.embed_query(query) if query_vector is None else query_vector
        allowed = None if books is None else {i for i, c in enumerate(self.chunks) if c.book in books}

        dense_scores: dict[int, float] = {}
        candidate_vectors: dict[int, np.ndarray] = {}
        if self._supabase:
            dense_rows = supabase_store.search_dense(
                self.kb_id, self._build_id, qv, POOL_SIZE, books
            )
            dense_order = []
            for row in dense_rows:
                index = self._chunk_indices.get(row["chunk_id"])
                if index is None:
                    raise supabase_store.SupabaseKBError(
                        f"Supabase dense search returned unknown chunk {row['chunk_id']!r}."
                    )
                if allowed is not None and index not in allowed:
                    continue
                dense_order.append(index)
                dense_scores[index] = row["similarity"]
                candidate_vectors[index] = row["embedding"]
            sims: np.ndarray | dict[int, float] = dense_scores
        else:
            sims = self.vectors @ qv
            dense_order = [
                int(i) for i in np.argsort(-sims)
                if allowed is None or int(i) in allowed
            ][:POOL_SIZE]

        bm25_scores = self.bm25.get_scores(tokenize(query))
        sparse_order = [
            int(i) for i in np.argsort(-bm25_scores)
            if bm25_scores[i] > 0 and (allowed is None or int(i) in allowed)
        ][:POOL_SIZE]

        dense_rank = {i: r for r, i in enumerate(dense_order, start=1)}
        sparse_rank = {i: r for r, i in enumerate(sparse_order, start=1)}
        fused: dict[int, float] = {}
        for ranks in (dense_rank, sparse_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)

        if self._supabase:
            missing = [i for i in fused if i not in candidate_vectors]
            fetched_vectors = supabase_store.load_vectors(
                self.kb_id,
                self._build_id,
                [self.chunks[i].id for i in missing],
            )
            for i in missing:
                candidate_vectors[i] = fetched_vectors[self.chunks[i].id]
                dense_scores[i] = float(candidate_vectors[i] @ qv)
            sims = dense_scores

        candidates = [i for i in fused if sims[i] >= min_cosine]
        selected = self._mmr(
            candidates,
            fused,
            sims,
            k,
            mmr_lambda,
            candidate_vectors if self._supabase else None,
        )
        hits = [
            Hit(self.chunks[i], fused[i], float(sims[i]), dense_rank.get(i), sparse_rank.get(i))
            for i in selected
        ]
        return trim_to_budget(hits, budget_tokens) if budget_tokens else hits

    def _mmr(
        self,
        candidates: list[int],
        fused: dict[int, float],
        sims: np.ndarray | dict[int, float],
        k: int,
        lam: float,
        candidate_vectors: dict[int, np.ndarray] | None = None,
    ) -> list[int]:
        if not candidates:
            return []
        top = max(fused[i] for i in candidates)
        relevance = {i: fused[i] / top for i in candidates}
        chosen: list[int] = []
        pool = set(candidates)

        def vector(index: int) -> np.ndarray:
            return candidate_vectors[index] if candidate_vectors is not None else self.vectors[index]

        while pool and len(chosen) < k:
            def value(i: int) -> float:
                redundancy = max(
                    (float(vector(i) @ vector(j)) for j in chosen), default=0.0
                )
                return lam * relevance[i] - (1 - lam) * redundancy

            best = max(pool, key=value)
            chosen.append(best)
            pool.remove(best)
        return chosen


def trim_to_budget(hits: list[Hit], budget_tokens: int) -> list[Hit]:
    """Keep whole chunks, best first, until the token budget is used."""
    kept, used = [], 0.0
    for hit in hits:
        cost = len(hit.chunk.text.split()) * WORD_TO_TOKEN
        if kept and used + cost > budget_tokens:
            break
        kept.append(hit)
        used += cost
    return kept


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Search a knowledge base.")
    parser.add_argument("query")
    parser.add_argument("--kb", default="se-sommerville9-ghezzi2")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-cosine", type=float, default=DEFAULT_MIN_COSINE)
    parser.add_argument("--chars", type=int, default=300, help="characters of text to show")
    args = parser.parse_args()
    kb = KnowledgeBase(args.kb)
    hits = kb.search(args.query, args.k, min_cosine=args.min_cosine)
    if not hits:
        print("(no relevant passage: low evidence)")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.chunk.source}] cos={hit.cosine:.3f} rrf={hit.score:.4f} "
              f"dense#{hit.dense_rank} bm25#{hit.sparse_rank}")
        print(f"   {hit.chunk.path}")
        print(f"   {hit.chunk.text[: args.chars]}...")


if __name__ == "__main__":
    _cli()

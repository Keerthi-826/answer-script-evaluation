"""Persist and load knowledge-base data through the Supabase REST API."""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests
from dotenv import load_dotenv

from .chunking import Chunk

load_dotenv()

log = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 1024
UPLOAD_BATCH_SIZE = 50
DOWNLOAD_PAGE_SIZE = 500
REQUEST_TIMEOUT = 120


class SupabaseKBError(RuntimeError):
    """Raised when Supabase cannot store or load a knowledge base."""


def enabled() -> bool:
    mode = os.getenv("KB_STORAGE", "local").strip().lower()
    if mode not in {"local", "supabase"}:
        raise ValueError("KB_STORAGE must be either 'local' or 'supabase'.")
    return mode == "supabase"


class SupabaseKBStore:
    def __init__(self) -> None:
        self.url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        self.key = (
            os.getenv("SUPABASE_SECRET_KEY", "").strip()
            or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        )
        if not self.url or not self.key:
            raise SupabaseKBError(
                "Supabase storage is enabled, but SUPABASE_URL or "
                "SUPABASE_SECRET_KEY is missing."
            )

    def _request(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, str] | None = None,
        payload: Any = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        request_headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Accept": "application/json",
        }
        if payload is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)

        try:
            response = requests.request(
                method,
                f"{self.url}/rest/v1/{table}",
                params=params,
                json=payload,
                headers=request_headers,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            detail = ""
            if response is not None:
                detail = f" ({response.status_code}: {response.text[:500]})"
            raise SupabaseKBError(
                f"Supabase request to {table} failed{detail}: {exc}"
            ) from exc

        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise SupabaseKBError(
                f"Supabase returned invalid JSON for {table}."
            ) from exc

    def _get_manifest_row(self, kb_id: str) -> dict[str, Any] | None:
        rows = self._request(
            "GET",
            "kb_manifests",
            params={
                "select": "active_build_id,manifest",
                "kb_id": f"eq.{kb_id}",
            },
        )
        return rows[0] if rows else None

    def store(
        self,
        kb_id: str,
        chunks: list[Chunk],
        vectors: np.ndarray,
        books_info: list[dict[str, Any]],
    ) -> dict[str, Any]:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(chunks), EMBEDDING_DIMENSIONS):
            raise ValueError(
                f"Expected one {EMBEDDING_DIMENSIONS}-dimension embedding per chunk; "
                f"got shape {vectors.shape} for {len(chunks)} chunks."
            )
        if not chunks:
            raise ValueError("Cannot store an empty knowledge base.")
        chunk_ids = [chunk.id for chunk in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Cannot store a knowledge base with duplicate chunk IDs.")

        build_id = uuid.uuid4().hex
        manifest = {
            "kb_id": kb_id,
            "embedding_model": "bge-m3",
            "dimensions": EMBEDDING_DIMENSIONS,
            "chunk_words": 300,
            "overlap_words": 50,
            "chunks": len(chunks),
            "books": books_info,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        for start in range(0, len(chunks), UPLOAD_BATCH_SIZE):
            records = []
            for ordinal in range(start, min(start + UPLOAD_BATCH_SIZE, len(chunks))):
                vector_literal = json.dumps(
                    vectors[ordinal].tolist(), separators=(",", ":")
                )
                records.append(
                    {
                        "kb_id": kb_id,
                        "build_id": build_id,
                        "ordinal": ordinal,
                        "chunk_id": chunks[ordinal].id,
                        "chunk": chunks[ordinal].to_dict(),
                        "embedding": vector_literal,
                    }
                )
            self._request(
                "POST",
                "kb_chunks",
                params={"on_conflict": "kb_id,build_id,chunk_id"},
                payload=records,
                headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            )

        self._request(
            "POST",
            "kb_manifests",
            params={"on_conflict": "kb_id"},
            payload={
                "kb_id": kb_id,
                "active_build_id": build_id,
                "manifest": manifest,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
        )

        try:
            self._request(
                "DELETE",
                "kb_chunks",
                params={
                    "kb_id": f"eq.{kb_id}",
                    "build_id": f"neq.{build_id}",
                },
                headers={"Prefer": "return=minimal"},
            )
        except SupabaseKBError:
            log.warning(
                "The new Supabase KB build is active, but stale builds could "
                "not be cleaned up.",
                exc_info=True,
            )

        return manifest

    @staticmethod
    def _parse_embedding(value: Any) -> list[float]:
        parsed = json.loads(value) if isinstance(value, str) else value
        if not isinstance(parsed, list) or len(parsed) != EMBEDDING_DIMENSIONS:
            raise SupabaseKBError(
                "A stored Supabase embedding has an unexpected shape."
            )
        return [float(item) for item in parsed]

    def load(self, kb_id: str) -> tuple[dict[str, Any], list[Chunk], str]:
        row = self._get_manifest_row(kb_id)
        if row is None:
            raise FileNotFoundError(
                f"Knowledge base {kb_id!r} was not found in Supabase."
            )

        build_id = row["active_build_id"]
        manifest = row["manifest"]
        chunks: list[Chunk] = []
        offset = 0
        while True:
            page = self._request(
                "GET",
                "kb_chunks",
                params={
                    "select": "ordinal,chunk",
                    "kb_id": f"eq.{kb_id}",
                    "build_id": f"eq.{build_id}",
                    "order": "ordinal.asc",
                },
                headers={
                    "Range-Unit": "items",
                    "Range": f"{offset}-{offset + DOWNLOAD_PAGE_SIZE - 1}",
                },
            )
            for record in page:
                chunks.append(Chunk.from_dict(record["chunk"]))
            offset += len(page)
            if len(page) < DOWNLOAD_PAGE_SIZE:
                break

        if len(chunks) != manifest.get("chunks"):
            raise SupabaseKBError(
                f"Supabase KB {kb_id!r} has {len(chunks)} chunks, but its "
                f"manifest declares {manifest.get('chunks')}."
            )
        if not chunks:
            raise SupabaseKBError(f"Supabase KB {kb_id!r} contains no chunks.")

        return manifest, chunks, build_id

    def search_dense(
        self,
        kb_id: str,
        build_id: str,
        query_vector: np.ndarray,
        match_count: int,
        books: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._request(
            "POST",
            "rpc/match_kb_chunks",
            payload={
                "p_kb_id": kb_id,
                "p_build_id": build_id,
                "p_query_embedding": json.dumps(
                    np.asarray(query_vector, dtype=np.float32).tolist(),
                    separators=(",", ":"),
                ),
                "p_match_count": match_count,
                "p_books": sorted(books) if books is not None else None,
            },
        )
        return [
            {
                "chunk_id": row["chunk_id"],
                "embedding": np.asarray(
                    self._parse_embedding(row["embedding"]), dtype=np.float32
                ),
                "similarity": float(row["similarity"]),
            }
            for row in rows
        ]

    def load_vectors(
        self, kb_id: str, build_id: str, chunk_ids: list[str]
    ) -> dict[str, np.ndarray]:
        if not chunk_ids:
            return {}
        rows = self._request(
            "POST",
            "rpc/get_kb_vectors",
            payload={
                "p_kb_id": kb_id,
                "p_build_id": build_id,
                "p_chunk_ids": chunk_ids,
            },
        )
        vectors = {
            row["chunk_id"]: np.asarray(
                self._parse_embedding(row["embedding"]), dtype=np.float32
            )
            for row in rows
        }
        missing = set(chunk_ids) - set(vectors)
        if missing:
            raise SupabaseKBError(
                f"Supabase did not return vectors for {len(missing)} KB chunks."
            )
        return vectors

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        rows = self._request(
            "GET",
            "kb_manifests",
            params={"select": "kb_id,manifest", "order": "kb_id.asc"},
        )
        return [
            {
                "kb_id": row["kb_id"],
                "chunks": row["manifest"].get("chunks", 0),
                "created": row["manifest"].get("created", ""),
                "books": [
                    {
                        "book_id": book.get("book_id"),
                        "cite": book.get("cite"),
                        "title": book.get("title"),
                        "chunks": book.get("chunks"),
                    }
                    for book in row["manifest"].get("books", [])
                ],
            }
            for row in rows
        ]


def store_kb(
    kb_id: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    books_info: list[dict[str, Any]],
) -> dict[str, Any]:
    return SupabaseKBStore().store(kb_id, chunks, vectors, books_info)


def load_kb(kb_id: str) -> tuple[dict[str, Any], list[Chunk], str]:
    return SupabaseKBStore().load(kb_id)


def search_dense(
    kb_id: str,
    build_id: str,
    query_vector: np.ndarray,
    match_count: int,
    books: set[str] | None = None,
) -> list[dict[str, Any]]:
    return SupabaseKBStore().search_dense(
        kb_id, build_id, query_vector, match_count, books
    )


def load_vectors(
    kb_id: str, build_id: str, chunk_ids: list[str]
) -> dict[str, np.ndarray]:
    return SupabaseKBStore().load_vectors(kb_id, build_id, chunk_ids)


def list_knowledge_bases() -> list[dict[str, Any]]:
    return SupabaseKBStore().list_knowledge_bases()

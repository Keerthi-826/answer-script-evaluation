import json

import numpy as np

from pipeline.retrieval.chunking import Chunk
from pipeline.retrieval.supabase_store import SupabaseKBStore


class FakeResponse:
    def __init__(self, value=None, status=200):
        self.value = value
        self.status_code = status
        self.text = ""
        self.content = b"" if value is None else b"json"

    def raise_for_status(self):
        return None

    def json(self):
        return self.value


def test_store_and_load_round_trip(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "test-key")
    manifest_rows = []
    chunk_rows = []

    def fake_request(method, url, *, params=None, json=None, headers=None, **kwargs):
        if url.endswith("/kb_manifests") and method == "GET":
            return FakeResponse(manifest_rows)
        if url.endswith("/kb_chunks") and method == "POST":
            chunk_rows.extend(json)
            return FakeResponse()
        if url.endswith("/kb_manifests") and method == "POST":
            manifest_rows[:] = [{
                "active_build_id": json["active_build_id"],
                "manifest": json["manifest"],
            }]
            return FakeResponse()
        if url.endswith("/kb_chunks") and method == "GET":
            start, end = map(int, headers["Range"].split("-"))
            rows = sorted(chunk_rows, key=lambda row: row["ordinal"])
            return FakeResponse(rows[start : end + 1])
        if url.endswith("/kb_chunks") and method == "DELETE":
            build_id = params["build_id"].replace("neq.", "", 1)
            chunk_rows[:] = [row for row in chunk_rows if row["build_id"] == build_id]
            return FakeResponse()
        raise AssertionError(f"Unexpected request: {method} {url}")

    monkeypatch.setattr("pipeline.retrieval.supabase_store.requests.request", fake_request)
    chunk = Chunk(
        id="som9:ch1:1.1:p1:c1",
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
        text="A software system.",
    )
    vectors = np.zeros((1, 1024), dtype=np.float32)
    vectors[0, 7] = 1.0
    store = SupabaseKBStore()

    manifest = store.store("test-kb", [chunk], vectors, [])
    loaded_manifest, loaded_chunks, loaded_build_id = store.load("test-kb")

    assert manifest["chunks"] == loaded_manifest["chunks"] == 1
    assert loaded_chunks == [chunk]
    assert loaded_build_id
    assert json.loads(chunk_rows[0]["embedding"]) == vectors[0].tolist()


def test_dense_search_and_candidate_vector_rpc_payloads(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "test-key")
    vector = np.zeros(1024, dtype=np.float32)
    vector[7] = 1.0
    embedding = json.dumps(vector.tolist())
    calls = []

    def fake_request(method, endpoint, *, payload=None, **kwargs):
        calls.append((method, endpoint, payload))
        if endpoint == "rpc/match_kb_chunks":
            return [{
                "chunk_id": "som9:ch1:1.1:p1:c1",
                "embedding": embedding,
                "similarity": 0.9,
            }]
        if endpoint == "rpc/get_kb_vectors":
            return [{
                "chunk_id": "som9:ch1:1.1:p1:c1",
                "embedding": embedding,
            }]
        raise AssertionError(f"Unexpected RPC: {endpoint}")

    store = SupabaseKBStore()
    monkeypatch.setattr(store, "_request", fake_request)

    matches = store.search_dense(
        "test-kb", "build-1", vector, 20, books={"som9"}
    )
    loaded_vectors = store.load_vectors(
        "test-kb", "build-1", ["som9:ch1:1.1:p1:c1"]
    )

    assert matches[0]["similarity"] == 0.9
    assert np.array_equal(matches[0]["embedding"], vector)
    assert np.array_equal(loaded_vectors["som9:ch1:1.1:p1:c1"], vector)
    assert calls[0][0:2] == ("POST", "rpc/match_kb_chunks")
    assert json.loads(calls[0][2]["p_query_embedding"]) == vector.tolist()
    assert calls[0][2]["p_books"] == ["som9"]
    assert calls[1][0:2] == ("POST", "rpc/get_kb_vectors")

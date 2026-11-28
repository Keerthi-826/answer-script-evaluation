import json

import numpy as np
import pytest

from pipeline import llm


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines
        self.consumed = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        for line in self.lines:
            self.consumed += 1
            yield line if isinstance(line, bytes) else json.dumps(line).encode()


def stream(pieces, **last):
    chunks = [{"response": p, "done": False} for p in pieces]
    chunks.append({"response": "", "done": True, "done_reason": "stop", "eval_count": 7, **last})
    return chunks


def patch_post(monkeypatch, response):
    captured = {}

    def fake_post(url, json=None, **kwargs):
        captured.update(url=url, payload=json, kwargs=kwargs)
        return response

    monkeypatch.setattr(llm.requests, "post", fake_post)
    return captured


def test_generate_text_streams_and_sends_options(monkeypatch):
    fake = FakeResponse(stream(["Hel", "lo ", "world"]))
    captured = patch_post(monkeypatch, fake)
    result = llm.generate_text("hi", "m", "http://x:1/", 50, num_ctx=4096, image_b64="AAA")
    assert result.text == "Hello world" and result.stop_reason == "done"
    assert result.eval_count == 7 and not result.truncated
    p = captured["payload"]
    assert captured["url"] == "http://x:1/api/generate"
    assert p["stream"] is True and p["options"]["num_predict"] == 50
    assert p["options"]["temperature"] == 0 and p["options"]["num_ctx"] == 4096
    assert p["images"] == ["AAA"] and "format" not in p
    assert captured["kwargs"]["stream"] is True and captured["kwargs"]["timeout"][1] >= 600


def test_length_stop_is_reported(monkeypatch):
    patch_post(monkeypatch, FakeResponse(stream(["abc"], done_reason="length")))
    result = llm.generate_text("hi", "m", "http://x", 3)
    assert result.stop_reason == "length" and result.truncated


def test_repetition_loop_is_stopped_early_and_collapsed(monkeypatch):
    sentence = "Software has many characteristics and this sentence repeats forever. "
    pieces = ["Intro text. "] + [sentence] * 5000
    fake = FakeResponse(stream(pieces))
    patch_post(monkeypatch, fake)
    result = llm.generate_text("hi", "m", "http://x", 100000)
    assert result.stop_reason == "runaway"
    assert fake.consumed < 100  # stopped after a few chunks, not 5000
    assert result.text.count("this sentence repeats forever") == 1
    assert result.text.startswith("Intro text.")


def test_whitespace_runaway_is_stopped(monkeypatch):
    fake = FakeResponse(stream(['{"a": 1}'] + ["\n"] * 5000))
    patch_post(monkeypatch, fake)
    result = llm.generate_text("hi", "m", "http://x", 100000)
    assert result.stop_reason == "runaway" and fake.consumed < 1500
    assert result.text == '{"a": 1}'


def test_short_repetition_is_not_a_runaway():
    assert llm.find_tail_repeat("Total " + "-" * 60) is None
    assert llm.find_tail_repeat("some normal varied text " * 1 + "ha " * 20) is None


def test_ollama_error_raises(monkeypatch):
    patch_post(monkeypatch, FakeResponse([{"error": "model not found"}]))
    with pytest.raises(llm.LLMError, match="model not found"):
        llm.generate_text("hi", "m", "http://x", 10)


def test_connection_failure_becomes_llm_error(monkeypatch):
    def boom(*a, **k):
        raise llm.requests.ConnectionError("refused")

    monkeypatch.setattr(llm.requests, "post", boom)
    with pytest.raises(llm.LLMError, match="refused"):
        llm.generate_text("hi", "m", "http://x", 10)


def test_generate_json_sends_schema_and_parses(monkeypatch):
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    captured = patch_post(monkeypatch, FakeResponse(stream(['{"ok": ', "true}"])))
    assert llm.generate_json("p", schema, "m", "http://x", 20) == {"ok": True}
    assert captured["payload"]["format"] == schema


def test_generate_json_rejects_bad_json(monkeypatch):
    patch_post(monkeypatch, FakeResponse(stream(['{"ok": tr'], done_reason="length")))
    with pytest.raises(llm.LLMError, match="valid JSON"):
        llm.generate_json("p", {}, "m", "http://x", 5)


def test_embed_batches_and_normalises(monkeypatch):
    calls = []

    class R:
        def __init__(self, n):
            self.n = n

        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[3.0, 4.0]] * self.n}

    def fake_post(url, json=None, **kwargs):
        calls.append(len(json["input"]))
        return R(len(json["input"]))

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.embed([f"t{i}" for i in range(40)], batch_size=16)
    assert calls == [16, 16, 8]
    assert out.shape == (40, 2) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert llm.embed([]).shape[0] == 0

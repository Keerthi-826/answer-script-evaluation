"""Shared Ollama client: streaming generation, JSON-schema output and embeddings.

Why streaming: a non-streaming call has one big timeout, and a long matching call on a
CPU-only machine (about 2.4 tokens/s) can legitimately run for over an hour. With
streaming, the read timeout only has to cover the gap between two chunks, and we can
stop a model that has fallen into a repetition loop.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests

log = logging.getLogger(__name__)

DEFAULT_KEEP_ALIVE = "30m"
# Time allowed between two streamed chunks. The first chunk only arrives after the
# prompt has been processed, which can take minutes on a CPU for a long prompt.
DEFAULT_READ_TIMEOUT = 1800
EMBED_BATCH_SIZE = 16

_RUNAWAY_MIN_SPAN = 400  # a repeated block must cover at least this many characters
_RUNAWAY_MAX_PERIOD = 400
_RUNAWAY_CHECK_EVERY = 500  # characters between repetition checks


class LLMError(RuntimeError):
    """Raised when Ollama returns an error or unusable output."""


@dataclass
class GenResult:
    text: str
    stop_reason: str  # "done" | "length" | "runaway"
    eval_count: int = 0

    @property
    def truncated(self) -> bool:
        return self.stop_reason != "done"


def find_tail_repeat(text: str) -> tuple[int, int] | None:
    """Return (period, repeats) if the text ends in a block repeated 3+ times.

    The repeated span must be at least ``_RUNAWAY_MIN_SPAN`` characters, so short
    legitimate repetition (a row of dashes, "ha ha ha") is not flagged.
    """
    n = len(text)
    for period in range(4, _RUNAWAY_MAX_PERIOD + 1):
        if 3 * period > n:
            break
        block = text[n - period :]
        if text[n - 2 * period : n - period] != block:
            continue
        if text[n - 3 * period : n - 2 * period] != block:
            continue
        reps = 3
        while n - (reps + 1) * period >= 0 and (
            text[n - (reps + 1) * period : n - reps * period] == block
        ):
            reps += 1
        if reps * period >= _RUNAWAY_MIN_SPAN:
            return period, reps
    return None


def collapse_tail_repeat(text: str) -> str:
    """Drop the repeated copies at the end, keeping one."""
    found = find_tail_repeat(text)
    if not found:
        return text
    period, reps = found
    return text[: len(text) - (reps - 1) * period]


def _is_runaway(text: str) -> bool:
    if len(text) > 300 and not text[-300:].strip():
        return True  # nothing but whitespace for a long stretch
    return find_tail_repeat(text) is not None


def generate_text(
    prompt: str,
    model: str,
    ollama_url: str,
    max_new_tokens: int,
    *,
    image_b64: str | None = None,
    images: list[str] | None = None,
    num_ctx: int | None = None,
    schema: dict[str, Any] | None = None,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    seed: int = 0,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
    runaway_guard: bool = True,
) -> GenResult:
    """Stream a completion from Ollama and return it with the reason it stopped."""
    options: dict[str, Any] = {
        "temperature": 0,
        "seed": seed,
        "num_predict": max_new_tokens,
    }
    if num_ctx:
        options["num_ctx"] = num_ctx
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": keep_alive,
        "options": options,
    }
    pictures = list(images or ([image_b64] if image_b64 else []))
    if pictures:
        payload["images"] = pictures
    if schema is not None:
        payload["format"] = schema

    pieces: list[str] = []
    length = 0
    next_check = _RUNAWAY_CHECK_EVERY
    stop_reason = "length"
    eval_count = 0
    text = ""
    try:
        with requests.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json=payload,
            stream=True,
            timeout=(10, read_timeout),
        ) as response:
            response.raise_for_status()
            for raw in response.iter_lines():
                if not raw:
                    continue
                chunk = json.loads(raw)
                if chunk.get("error"):
                    raise LLMError(str(chunk["error"]))
                piece = chunk.get("response", "")
                if piece:
                    pieces.append(piece)
                    length += len(piece)
                if chunk.get("done"):
                    eval_count = int(chunk.get("eval_count") or 0)
                    stop_reason = (
                        "length" if chunk.get("done_reason") == "length" else "done"
                    )
                    break
                if runaway_guard and length >= next_check:
                    next_check = length + _RUNAWAY_CHECK_EVERY
                    text = "".join(pieces)
                    if _is_runaway(text):
                        stop_reason = "runaway"
                        break
    except requests.RequestException as exc:
        raise LLMError(f"Ollama request failed: {exc}") from exc

    text = "".join(pieces)
    if stop_reason == "runaway":
        text = collapse_tail_repeat(text).rstrip()
        log.warning("Model output stopped: repetition loop after %d chars", length)
    return GenResult(text=text.strip(), stop_reason=stop_reason, eval_count=eval_count)


def generate_json(
    prompt: str,
    schema: dict[str, Any],
    model: str,
    ollama_url: str,
    max_new_tokens: int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate output constrained to a JSON schema (Ollama structured outputs)."""
    result = generate_text(
        prompt, model, ollama_url, max_new_tokens, schema=schema, **kwargs
    )
    try:
        parsed = json.loads(result.text)
    except json.JSONDecodeError as exc:
        raise LLMError(
            f"Model did not return valid JSON (stopped: {result.stop_reason}): "
            f"{result.text[:200]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def embed(
    texts: list[str],
    model: str = "bge-m3",
    ollama_url: str = "http://localhost:11434",
    *,
    normalize: bool = True,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    """Embed texts in batches and return a float32 matrix (rows L2-normalised)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    rows: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            response = requests.post(
                f"{ollama_url.rstrip('/')}/api/embed",
                json={"model": model, "input": batch, "keep_alive": keep_alive},
                timeout=600,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Embedding request failed: {exc}") from exc
        embeddings = response.json().get("embeddings")
        if not embeddings or len(embeddings) != len(batch):
            raise LLMError("Ollama returned the wrong number of embeddings.")
        rows.extend(embeddings)
    matrix = np.asarray(rows, dtype=np.float32)
    if normalize:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
    return matrix

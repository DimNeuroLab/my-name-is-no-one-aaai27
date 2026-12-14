"""Pluggable embedding backends with an on-disk cache.

The analysis needs one vector per label string. Which embedder supplies it is
deliberately swappable, because the hypothesis under test is about embedding
geometry in general, not about one vendor's space. Running the whole analysis
under two unrelated embedders is the cheapest robustness check available: a
geometric effect that only appears in one space is a property of that space.

Backends
--------
``openai``      /v1/embeddings, needs ``OPENAI_API_KEY``.
``voyage``      /v1/embeddings, needs ``VOYAGE_API_KEY``.
``sentence``    local ``sentence-transformers``, no network at inference time.
``hash``        deterministic offline pseudo-vectors. SMOKE TEST ONLY.

``hash`` exists so the pipeline can be exercised end to end without network
access. Its vectors carry no semantics whatsoever, so any "result" it produces
is meaningless by construction. Every entry point refuses to write a headline
result under it unless ``--allow-fake`` is passed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

FAKE_BACKEND = "hash"


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class EmbeddingCache:
    """JSON-backed cache keyed by (backend, model, text)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._data: dict[str, list[float]] = {}
        if path is not None and path.exists():
            self._data = json.loads(path.read_text())

    @staticmethod
    def key(backend: str, model: str, text: str) -> str:
        return f"{backend}::{model}::{text}"

    def get(self, key: str) -> list[float] | None:
        return self._data.get(key)

    def put(self, key: str, vector: Sequence[float]) -> None:
        self._data[key] = list(map(float, vector))

    def flush(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def _post_json(url: str, headers: dict, payload: dict, timeout: int = 120) -> dict:
    import requests

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if response.status_code >= 400:
        raise RuntimeError(
            f"{url} returned {response.status_code}: {response.text[:400]}"
        )
    return response.json()


def _openai_embed(texts: Sequence[str], model: str) -> list[list[float]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    body = _post_json(
        "https://api.openai.com/v1/embeddings",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        {"model": model, "input": list(texts)},
    )
    ordered = sorted(body["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in ordered]


def _voyage_embed(texts: Sequence[str], model: str) -> list[list[float]]:
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise RuntimeError("VOYAGE_API_KEY is not set")
    body = _post_json(
        "https://api.voyageai.com/v1/embeddings",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        {"model": model, "input": list(texts), "input_type": "document"},
    )
    ordered = sorted(body["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in ordered]


_SENTENCE_MODEL_CACHE: dict[str, object] = {}


def _sentence_embed(texts: Sequence[str], model: str) -> list[list[float]]:
    from sentence_transformers import SentenceTransformer

    if model not in _SENTENCE_MODEL_CACHE:
        _SENTENCE_MODEL_CACHE[model] = SentenceTransformer(model)
    encoder = _SENTENCE_MODEL_CACHE[model]
    return [list(map(float, vector)) for vector in encoder.encode(list(texts))]


def _hash_embed(texts: Sequence[str], model: str, dim: int = 256) -> list[list[float]]:
    """Deterministic nonsense vectors. Structure-free by construction."""

    out = []
    for text in texts:
        digest = hashlib.sha256(f"{model}::{text}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        out.append(list(map(float, rng.normal(size=dim))))
    return out


BACKENDS: dict[str, Callable[[Sequence[str], str], list[list[float]]]] = {
    "openai": _openai_embed,
    "voyage": _voyage_embed,
    "sentence": _sentence_embed,
    FAKE_BACKEND: _hash_embed,
}

DEFAULT_MODELS = {
    "openai": "text-embedding-3-large",
    "voyage": "voyage-3",
    "sentence": "all-mpnet-base-v2",
    FAKE_BACKEND: "deterministic-nonsense-v1",
}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def embed_labels(
    labels: Iterable[str],
    backend: str = FAKE_BACKEND,
    model: str | None = None,
    cache_path: Path | None = None,
    batch_size: int = 128,
    template: str = "{label}",
) -> dict[str, np.ndarray]:
    """Return ``{label: unit_vector}``.

    ``template`` controls what is actually embedded. The bare label is the
    default; something like ``"a node called {label}"`` is worth running as a
    sensitivity check, since single tokens sit in an unusual part of most
    embedding spaces and results should not hinge on that.

    Vectors are L2-normalised, so every downstream similarity is a plain dot
    product and every feature is scale-free.
    """

    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
    model = model or DEFAULT_MODELS[backend]
    labels = sorted(set(labels))
    cache = EmbeddingCache(cache_path)

    missing = [
        label
        for label in labels
        if cache.get(EmbeddingCache.key(backend, model, template.format(label=label)))
        is None
    ]
    encode = BACKENDS[backend]
    for start in range(0, len(missing), batch_size):
        chunk = missing[start : start + batch_size]
        texts = [template.format(label=label) for label in chunk]
        for label, vector in zip(chunk, encode(texts, model)):
            cache.put(EmbeddingCache.key(backend, model, template.format(label=label)), vector)
    cache.flush()

    out: dict[str, np.ndarray] = {}
    for label in labels:
        raw = cache.get(EmbeddingCache.key(backend, model, template.format(label=label)))
        vector = np.asarray(raw, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError(f"zero vector for label {label!r}")
        out[label] = vector / norm
    return out


def is_fake(backend: str) -> bool:
    return backend == FAKE_BACKEND

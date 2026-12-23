"""Embedding backends.

* :class:`E5Embedder` - the real model, ``intfloat/multilingual-e5-base`` via sentence-transformers.
  E5 models REQUIRE the prefixes ``"query: "`` and ``"passage: "``; they are added here.
* :class:`OfflineHashingEmbedder` - a deterministic, dependency-free **test stand-in** (hashed
  word/character n-gram features, with Telugu terms expanded through the glossary). It lets the
  whole system run and be tested without downloading a model. It is NOT a semantic model; results
  produced with it must never be reported as research results.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

from ..config import Settings
from ..language.glossary import translate_with_glossary
from ..logging_utils import get_logger
from ..textutils import TELUGU_RE, content_terms, light_normalize, normalize_text, tokenize

log = get_logger("embeddings")


class Embedder(Protocol):
    name: str
    is_test_only: bool
    default_min_similarity: float

    @property
    def dim(self) -> int: ...
    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Embedder:
    """multilingual-e5 via sentence-transformers (cosine similarity on L2-normalised vectors)."""

    is_test_only = False
    default_min_similarity = 0.0  # uncalibrated -> disabled; calibrate with scripts/calibrate_thresholds.py

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base", batch_size: int = 16, model=None, device: str | None = None):
        self.name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = model

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("sentence-transformers is not installed (pip install -r requirements.txt).") from exc
            log.info("Loading embedding model %s (first run downloads ~1 GB) ...", self.name)
            self._model = SentenceTransformer(self.name, device=self._device)
            try:
                self._model.max_seq_length = min(512, getattr(self._model, "max_seq_length", 512) or 512)
            except Exception:  # pragma: no cover
                pass
        return self._model

    @property
    def dim(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            [prefix + light_normalize(t) for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "query: ")


class OfflineHashingEmbedder:
    """Deterministic hashed-feature embedder (TEST STAND-IN, not a semantic model)."""

    is_test_only = True
    default_min_similarity = 0.0

    def __init__(self, dim: int = 1024):
        self._dim = dim
        self.name = f"offline-hashing-{dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> Counter:
        text = normalize_text(text)
        if TELUGU_RE.search(text):
            g = translate_with_glossary(text)
            text = g.text + " " + " ".join(g.unmatched)
        terms = content_terms(text)
        feats: Counter = Counter()
        for t in terms:
            feats[("u", t)] += 1.0
        for a, b in zip(terms, terms[1:]):
            feats[("b", a, b)] += 0.5
        for tok in tokenize(text):
            if len(tok) >= 5:
                for i in range(len(tok) - 3):
                    feats[("c", tok[i : i + 4])] += 0.15
        return feats

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for feat, w in self._features(text).items():
            h = zlib.crc32("|".join(feat).encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            v[h % self._dim] += sign * (1.0 + math.log(w) if w >= 1 else w)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.ascontiguousarray(np.stack([self._vec(t) for t in texts]), dtype=np.float32)

    embed_queries = embed_passages


def create_embedder(settings: Settings) -> Embedder:
    """Create the configured embedder.

    ``EMBEDDING_BACKEND``: ``e5`` (fail loudly), ``offline`` (test stand-in) or ``auto`` (try E5, fall
    back to the offline stand-in with a loud warning).
    """
    backend = settings.embedding_backend
    if backend == "offline":
        return OfflineHashingEmbedder()
    try:
        emb = E5Embedder(settings.embedding_model, batch_size=settings.embedding_batch_size)
        _ = emb.dim  # force model load so failures surface here
        return emb
    except Exception as exc:  # noqa: BLE001
        if backend == "e5":
            raise RuntimeError(f"Could not load embedding model {settings.embedding_model!r}: {exc}") from exc
        log.warning(
            "Could not load %s (%s: %s). FALLING BACK to the offline hashing embedder - "
            "retrieval quality is NOT representative. Install sentence-transformers / check network.",
            settings.embedding_model, type(exc).__name__, str(exc)[:150],
        )
        emb = OfflineHashingEmbedder()
        emb.fallback_reason = f"{type(exc).__name__}: {str(exc)[:150]}"  # type: ignore[attr-defined]
        return emb

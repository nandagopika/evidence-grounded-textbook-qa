"""Okapi BM25 implemented from scratch (small, dependency-free, inspectable).

score(D, Q) = sum_t idf(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))        (always positive; Lucene/BM25+ variant)

Each distinct query term is counted once. ``explain`` returns per-term contributions, which the
retrieval-comparison dashboard uses to show *why* a passage matched.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Sequence

import numpy as np


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len = np.zeros(0, dtype=np.float32)
        self._postings: dict[str, list[tuple[int, int]]] = {}

    def fit(self, docs: Sequence[Sequence[str]]) -> "BM25Index":
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, toks in enumerate(docs):
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.n_docs = len(lengths)
        self.doc_len = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self._postings = dict(postings)
        return self

    def doc_freq(self, term: str) -> int:
        return len(self._postings.get(term, ()))

    def idf(self, term: str) -> float:
        """IDF of a term; unseen terms get the maximum IDF (df = 0)."""
        df = self.doc_freq(term)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _term_score(self, tf: int, dl: float, idf: float) -> float:
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
        return idf * tf * (self.k1 + 1.0) / denom

    def scores(self, query_terms: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float64)
        for term in set(query_terms):
            post = self._postings.get(term)
            if not post:
                continue
            idf = self.idf(term)
            for doc_idx, tf in post:
                out[doc_idx] += self._term_score(tf, float(self.doc_len[doc_idx]), idf)
        return out

    def search(self, query_terms: Sequence[str], k: int) -> tuple[list[int], list[float]]:
        """Top-k documents with a strictly positive score, best first (ties by lower index)."""
        if self.n_docs == 0 or k <= 0:
            return [], []
        s = self.scores(query_terms)
        order = [int(i) for i in np.lexsort((np.arange(self.n_docs), -s)) if s[i] > 0][:k]
        return order, [float(s[i]) for i in order]

    def explain(self, query_terms: Sequence[str], doc_idx: int) -> dict[str, float]:
        """Per-term score contribution for one document (terms with no match are omitted)."""
        contrib: dict[str, float] = {}
        for term in set(query_terms):
            for d, tf in self._postings.get(term, ()):
                if d == doc_idx:
                    contrib[term] = self._term_score(tf, float(self.doc_len[d]), self.idf(term))
        return dict(sorted(contrib.items(), key=lambda kv: -kv[1]))

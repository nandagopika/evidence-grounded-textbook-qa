"""FAISS vector store (exact inner-product search on L2-normalised vectors = cosine similarity).

``IndexFlatIP`` is exact and fast enough for textbook-scale corpora (thousands of chunks); an
approximate index (IVF/HNSW) would add tuning complexity without benefit at this scale.
"""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    def __init__(self, dim: int, index: "faiss.Index | None" = None):
        self.dim = dim
        self.index = index if index is not None else faiss.IndexFlatIP(dim)

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        self.index.add(vectors)

    def search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        """Return (ids, scores) of the top-k most similar vectors, best first."""
        if self.size == 0 or k <= 0:
            return [], []
        q = np.ascontiguousarray(np.asarray(query, dtype=np.float32).reshape(1, -1))
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dimension {q.shape[1]} != index dimension {self.dim}")
        scores, ids = self.index.search(q, min(k, self.size))
        pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def save(self, path: Path | str) -> None:
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path | str) -> "FaissStore":
        index = faiss.read_index(str(path))
        return cls(index.d, index)

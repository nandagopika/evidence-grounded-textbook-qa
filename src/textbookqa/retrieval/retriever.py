"""Dense (FAISS), sparse (BM25) and hybrid (RRF) retrieval over one :class:`DocumentIndex`."""
from __future__ import annotations

from ..config import Settings
from ..indexing.index_manager import DocumentIndex
from ..models import ProcessedQuery, RetrievedChunk
from ..textutils import content_terms
from .fusion import reciprocal_rank_fusion

METHODS = ("dense", "sparse", "hybrid")


class Retriever:
    def __init__(self, index: DocumentIndex, settings: Settings):
        self.index = index
        self.settings = settings

    # ---- single-method helpers -------------------------------------------------
    def _dense(self, q: ProcessedQuery, k: int):
        ids, scores = self.index.dense_search(q.dense_text, k)
        return ids, scores

    def _sparse(self, q: ProcessedQuery, k: int):
        terms = content_terms(q.sparse_text)
        return self.index.sparse_search(terms, k)

    def _wrap(self, idx: int, rank: int, score: float, method: str, **extra) -> RetrievedChunk:
        return RetrievedChunk(chunk=self.index.chunks[idx], rank=rank, score=score, method=method, **extra)

    # ---- public API ----------------------------------------------------------------
    def retrieve(self, q: ProcessedQuery, method: str = "hybrid", top_k: int | None = None) -> list[RetrievedChunk]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        top_k = top_k or self.settings.top_k
        pool = max(self.settings.candidate_k, top_k)
        if method == "dense":
            ids, scores = self._dense(q, top_k)
            return [self._wrap(i, r, s, "dense", dense_rank=r, dense_score=s) for r, (i, s) in enumerate(zip(ids, scores), 1)]
        if method == "sparse":
            ids, scores = self._sparse(q, top_k)
            return [self._wrap(i, r, s, "sparse", sparse_rank=r, sparse_score=s) for r, (i, s) in enumerate(zip(ids, scores), 1)]
        return self._hybrid(q, top_k, pool)

    def _hybrid(self, q: ProcessedQuery, top_k: int, pool: int) -> list[RetrievedChunk]:
        d_ids, d_scores = self._dense(q, pool)
        s_ids, s_scores = self._sparse(q, pool)
        d_map = {i: (r, sc) for r, (i, sc) in enumerate(zip(d_ids, d_scores), 1)}
        s_map = {i: (r, sc) for r, (i, sc) in enumerate(zip(s_ids, s_scores), 1)}
        fused = reciprocal_rank_fusion(
            {"dense": d_ids, "sparse": s_ids},
            k=self.settings.rrf_k,
            weights={"dense": self.settings.dense_weight, "sparse": self.settings.sparse_weight},
        )[:top_k]
        out = []
        for rank, f in enumerate(fused, 1):
            i = int(f.item)
            dr, ds = d_map.get(i, (None, None))
            sr, ss = s_map.get(i, (None, None))
            out.append(self._wrap(i, rank, f.score, "hybrid", dense_rank=dr, dense_score=ds, sparse_rank=sr, sparse_score=ss, rrf_score=f.score))
        return out

    def compare(self, q: ProcessedQuery, top_k: int | None = None) -> dict[str, list[RetrievedChunk]]:
        """Run all three methods (used by the retrieval-comparison dashboard)."""
        top_k = top_k or self.settings.top_k
        return {m: self.retrieve(q, m, top_k) for m in METHODS}

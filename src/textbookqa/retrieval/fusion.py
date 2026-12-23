"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

RRF_score(d) = sum over rankers r of  w_r / (k + rank_r(d))

Using ranks (not raw scores) means BM25 scores and cosine similarities - which live on different
scales - can be fused without normalisation. ``k`` (default 60) damps the influence of top ranks.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Hashable, Mapping, Sequence


@dataclass
class FusedItem:
    item: Hashable
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # ranker name -> 1-based rank


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Hashable]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[FusedItem]:
    """Fuse several ranked lists. Duplicates inside one list are ignored after their first rank.

    Ties are broken by the best (lowest) individual rank, then by ``str(item)`` for determinism.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    weights = weights or {}
    scores: dict[Hashable, float] = defaultdict(float)
    ranks: dict[Hashable, dict[str, int]] = defaultdict(dict)
    for name, ranked in rankings.items():
        w = float(weights.get(name, 1.0))
        for rank, item in enumerate(ranked, start=1):
            if name in ranks[item]:
                continue
            ranks[item][name] = rank
            scores[item] += w / (k + rank)
    order = sorted(scores, key=lambda i: (-scores[i], min(ranks[i].values()), str(i)))
    return [FusedItem(i, scores[i], dict(ranks[i])) for i in order]

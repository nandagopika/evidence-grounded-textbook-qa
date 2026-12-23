"""Evaluation metrics (pure functions; unit-tested against hand-computed values).

Retrieval (page-level relevance): a retrieved chunk is *relevant* if any of its PDF pages is in the
question's ``gold_pages``.
    Precision@K = relevant chunks in top-K / K
    Recall@K    = |gold pages covered by the top-K chunks| / |gold pages|
    MRR         = mean over questions of 1 / rank of the first relevant chunk (0 if none)
Answer quality: key-point recall (correctness proxy), token F1, claim-level faithfulness,
unsupported-claim rate, citation validity / precision. Abstention: precision/recall/F1 with
"should abstain" (unanswerable question) as the positive class.
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ..models import Chunk
from ..textutils import content_terms, tokenize

NAN = float("nan")


# ----------------------------------------------------------------------------- retrieval
def chunk_is_relevant(chunk: Chunk, gold_pages: Iterable[int]) -> bool:
    return bool(set(chunk.pages) & set(gold_pages))


def precision_at_k(relevance: Sequence[bool], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for r in list(relevance)[:k] if r) / k


def recall_at_k_pages(retrieved_pages: Sequence[Sequence[int]], gold_pages: Iterable[int], k: int) -> float:
    gold = set(gold_pages)
    if not gold:
        return NAN
    covered: set[int] = set()
    for pages in list(retrieved_pages)[:k]:
        covered.update(pages)
    return len(gold & covered) / len(gold)


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    for i, r in enumerate(relevance, 1):
        if r:
            return 1.0 / i
    return 0.0


def hit_at_k(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(list(relevance)[:k]) else 0.0


# ----------------------------------------------------------------------------- latency / stats
def latency_stats(values: Sequence[float]) -> dict[str, float]:
    v = [x for x in values if x is not None and not math.isnan(x)]
    if not v:
        return {"mean_ms": NAN, "p50_ms": NAN, "p95_ms": NAN}
    return {"mean_ms": float(np.mean(v)), "p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95))}


def mean_ignore_nan(values: Iterable[float]) -> float:
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else NAN


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean (deterministic given ``seed``)."""
    v = [x for x in values if x is not None and not math.isnan(x)]
    if not v:
        return NAN, NAN
    if len(v) == 1:
        return v[0], v[0]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n_resamples))
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return lo, hi


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Paired percentile-bootstrap CI for ``mean(a) - mean(b)`` over the SAME questions.

    ``a`` and ``b`` are per-question scores of two systems in the same order (NaN pairs are dropped).
    If the CI excludes 0 the difference is unlikely to be sampling noise at the chosen ``alpha``.
    ``p_two_sided`` is the (approximate) bootstrap p-value for the null hypothesis of no difference.
    """
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and not (math.isnan(x) or math.isnan(y))]
    if not pairs:
        return {"n": 0, "mean_diff": NAN, "ci_low": NAN, "ci_high": NAN, "p_two_sided": NAN}
    diffs = [x - y for x, y in pairs]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_resamples))
    lo, hi = means[int((alpha / 2) * n_resamples)], means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    frac_le0 = sum(1 for m in means if m <= 0) / n_resamples
    frac_ge0 = sum(1 for m in means if m >= 0) / n_resamples
    return {"n": n, "mean_diff": sum(diffs) / n, "ci_low": lo, "ci_high": hi, "p_two_sided": min(1.0, 2 * min(frac_le0, frac_ge0))}


# ----------------------------------------------------------------------------- answer quality
def token_f1(prediction: str, reference: str) -> float:
    p, r = content_terms(prediction), content_terms(reference)
    if not p or not r:
        return 0.0
    from collections import Counter

    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def key_point_recall(answer: str, key_points: Sequence[str], min_term_overlap: float = 0.8) -> float:
    """Share of key points covered by the answer (a key point is covered when >= 80% of its content
    stems occur in the answer). A transparent, deterministic *proxy* for answer correctness; use an
    LLM judge or human grading for final research numbers."""
    a_terms = set(content_terms(answer))
    scored = []
    for kp in key_points:
        terms = set(content_terms(kp))
        if not terms:
            continue
        scored.append(len(terms & a_terms) / len(terms) >= min_term_overlap)
    return (sum(scored) / len(scored)) if scored else NAN


def abstention_prf(should_abstain: Sequence[bool], abstained: Sequence[bool]) -> dict[str, float]:
    """Precision/recall/F1 with 'abstain' as the positive class, plus the confusion counts."""
    y_true = [int(x) for x in should_abstain]
    y_pred = [int(x) for x in abstained]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None, zero_division=0)
    return {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "tp": tp, "fp": fp, "fn": fn, "tn": tn}

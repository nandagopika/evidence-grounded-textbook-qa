"""Calibrate the abstention thresholds (query-term coverage, dense similarity floor).

Only the *retrieval-side* signals are swept (no LLM calls), so calibration is fast and free. To limit
optimism the dataset is split into a dev part (used to pick thresholds) and a held-out part (used to
report the result). With a small dataset treat the output as a rough guide, not a guarantee.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from ..pipelines.qa_pipeline import QAPipeline
from .dataset import EvalDataset
from .metrics import abstention_prf


def collect_signals(dataset: EvalDataset, pipeline: QAPipeline) -> pd.DataFrame:
    rows = []
    for q in dataset.questions:
        pq = pipeline.query_processor.process(q.question)
        retrieved = pipeline.retriever.retrieve(pq, "hybrid", pipeline.settings.top_k)
        cov, _ = pipeline.sufficiency.coverage(pq, retrieved)
        dense = [rc.dense_score for rc in retrieved if rc.dense_score is not None]
        rows.append({"id": q.id, "answerable": q.answerable, "language": q.language, "coverage": cov, "top_dense": max(dense) if dense else float("nan")})
    return pd.DataFrame(rows)


def sweep(signals: pd.DataFrame, cov_grid=None, dense_grid=None) -> pd.DataFrame:
    cov_grid = cov_grid if cov_grid is not None else np.round(np.arange(0.0, 1.0001, 0.05), 2)
    if dense_grid is None:
        d = signals["top_dense"].dropna()
        dense_grid = [0.0] + (list(np.round(np.linspace(d.min(), d.max(), 15), 3)) if len(d) else [])
    rows = []
    for tc in cov_grid:
        for td in dense_grid:
            pred = (signals["coverage"] < tc) | (signals["top_dense"].fillna(1.0) < td)
            prf = abstention_prf((~signals["answerable"]).tolist(), pred.tolist())
            ans = signals["answerable"]
            rows.append({"min_query_coverage": float(tc), "min_dense_similarity": float(td), **{k: prf[k] for k in ("precision", "recall", "f1")},
                         "false_abstention_rate": float(pred[ans].mean()) if ans.any() else float("nan")})
    return pd.DataFrame(rows)


def best_row(sw: pd.DataFrame) -> pd.Series:
    """Highest F1; ties broken by lower false-abstention rate, then by the simpler (lower) thresholds."""
    return sw.sort_values(["f1", "false_abstention_rate", "min_dense_similarity", "min_query_coverage"], ascending=[False, True, True, True]).iloc[0]


def calibrate(dataset: EvalDataset, pipeline: QAPipeline, holdout: float = 0.3, seed: int = 0) -> dict:
    sig = collect_signals(dataset, pipeline)
    rng = random.Random(seed)
    ids_pos = [i for i, a in zip(sig["id"], sig["answerable"]) if a]
    ids_neg = [i for i, a in zip(sig["id"], sig["answerable"]) if not a]
    rng.shuffle(ids_pos), rng.shuffle(ids_neg)
    n_hold = lambda ids: int(round(len(ids) * holdout))
    held = set(ids_pos[: n_hold(ids_pos)]) | set(ids_neg[: n_hold(ids_neg)])
    dev, test = sig[~sig["id"].isin(held)], sig[sig["id"].isin(held)]
    sw_dev = sweep(dev)
    best = best_row(sw_dev)
    out = {"n_dev": len(dev), "n_holdout": len(test), "best_on_dev": best.to_dict(), "sweep_dev": sw_dev}
    if len(test):
        pred = (test["coverage"] < best["min_query_coverage"]) | (test["top_dense"].fillna(1.0) < best["min_dense_similarity"])
        out["holdout"] = abstention_prf((~test["answerable"]).tolist(), pred.tolist())
    return out

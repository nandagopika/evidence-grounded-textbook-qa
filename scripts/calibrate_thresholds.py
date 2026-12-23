#!/usr/bin/env python
"""Calibrate abstention thresholds on an annotated dataset (no LLM calls).

    python scripts/calibrate_thresholds.py --pdf book.pdf --dataset dev_set.json
Prints the best (coverage, dense-similarity) thresholds on a dev split and their performance on a
held-out split; put the values into .env as MIN_QUERY_COVERAGE and MIN_DENSE_SIMILARITY.
"""
import argparse

import _common  # noqa: F401
from _common import ROOT

from textbookqa.app_context import create_context
from textbookqa.evaluation.calibration import calibrate
from textbookqa.evaluation.dataset import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--pdf")
    ap.add_argument("--dataset")
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ctx = create_context()
    if args.sample:
        rec, ds_path = ctx.manager.add_sample(), ROOT / "data" / "sample" / "eval_dataset_sample.json"
    else:
        if not (args.pdf and args.dataset):
            ap.error("give --sample, or both --pdf and --dataset")
        rec, ds_path = ctx.manager.add_pdf_path(args.pdf), args.dataset
    pipe = ctx.pipeline(rec.doc_id, use_llm=False)
    out = calibrate(load_dataset(ds_path), pipe, args.holdout, args.seed)
    b = out["best_on_dev"]
    print(f"Dev questions: {out['n_dev']}  held-out: {out['n_holdout']}")
    print(f"Best on dev -> MIN_QUERY_COVERAGE={b['min_query_coverage']:.2f}  MIN_DENSE_SIMILARITY={b['min_dense_similarity']:.3f}  (F1={b['f1']:.3f})")
    if "holdout" in out:
        h = out["holdout"]
        print(f"Held-out abstention: precision={h['precision']:.3f} recall={h['recall']:.3f} F1={h['f1']:.3f}  (TP={h['tp']} FP={h['fp']} FN={h['fn']} TN={h['tn']})")
    print("Caution: small datasets give unstable thresholds. Re-check on fresh questions before relying on them.")
    if ctx.embedder.is_test_only:
        print("NOTE: offline TEST embedder in use - dense-similarity values are not transferable to multilingual-e5.")


if __name__ == "__main__":
    main()

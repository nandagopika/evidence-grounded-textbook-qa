#!/usr/bin/env python
"""Evaluate the four systems on a dataset.

    python scripts/run_evaluation.py --sample                       # synthetic smoke test
    python scripts/run_evaluation.py --pdf book.pdf --dataset my_eval.json --out results/my_run
Options: --modes no_rag semantic_rag hybrid_rag hybrid_verified, --limit N, --language en|te, --llm-judge
"""
import argparse
from datetime import datetime
from pathlib import Path

import _common  # noqa: F401
from _common import ROOT

from textbookqa.app_context import create_context
from textbookqa.evaluation.dataset import load_dataset
from textbookqa.evaluation.report import save_run
from textbookqa.evaluation.runner import run_evaluation
from textbookqa.models import Mode
from textbookqa.verification.verifier import LLMClaimVerifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="use the bundled synthetic textbook + dataset")
    ap.add_argument("--pdf", help="textbook PDF to index/evaluate")
    ap.add_argument("--dataset", help="evaluation dataset (.json or .csv)")
    ap.add_argument("--modes", nargs="+", default=[m.value for m in Mode], choices=[m.value for m in Mode])
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--language", choices=["en", "te"], help="only questions in this language")
    ap.add_argument("--out", help="output directory (default: results/<timestamp>)")
    ap.add_argument("--llm-judge", action="store_true", help="use Gemini (not the lexical verifier) to judge faithfulness")
    ap.add_argument("--no-llm", action="store_true", help="never call Gemini (offline extractive generator)")
    args = ap.parse_args()

    ctx = create_context()
    if args.sample:
        rec = ctx.manager.add_sample()
        dataset_path = ROOT / "data" / "sample" / "eval_dataset_sample.json"
    else:
        if not (args.pdf and args.dataset):
            ap.error("give --sample, or both --pdf and --dataset")
        rec = ctx.manager.add_pdf_path(args.pdf)
        dataset_path = Path(args.dataset)
    ds = load_dataset(dataset_path).subset(language=args.language, limit=args.limit)
    pipe = ctx.pipeline(rec.doc_id, use_llm=not args.no_llm)
    verifier = LLMClaimVerifier(pipe.llm, pipe.lexical_verifier) if (args.llm_judge and pipe.llm is not None) else None
    print(f"Dataset: {ds.name} ({len(ds.questions)} questions: {ds.n_answerable} answerable / {ds.n_unanswerable} unanswerable)")
    print(f"Embedder: {ctx.embedder.name} | Gemini: {'yes' if pipe.llm else 'no (offline extractive generator)'}")
    run = run_evaluation(ds, pipe, [Mode(m) for m in args.modes], verifier=verifier, progress=lambda d, t, m: print(f"\r  {d}/{t} {m:40s}", end="", flush=True))
    print()
    out = Path(args.out) if args.out else ctx.settings.results_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    save_run(run, out)
    print("\n" + run.banner + "\n")
    cols = ["system", "correctness", "faithfulness", "unsupported_claim_rate", "citation_precision", "abstention_precision", "abstention_recall", "abstention_f1", "mrr", "latency_mean_ms"]
    print(run.summary[[c for c in cols if c in run.summary]].round(3).to_string(index=False))
    if run.skipped_systems:
        print("\nSkipped:", run.skipped_systems)
    print(f"\nFull report: {out / 'report.md'}")


if __name__ == "__main__":
    main()

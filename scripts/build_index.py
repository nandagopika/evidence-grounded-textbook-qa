#!/usr/bin/env python
"""Index a PDF:  python scripts/build_index.py path/to/textbook.pdf [--force]   (or --sample)"""
import argparse

import _common  # noqa: F401

from textbookqa.app_context import create_context


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", nargs="?", help="path to a text-based PDF")
    ap.add_argument("--sample", action="store_true", help="index the bundled synthetic sample textbook")
    ap.add_argument("--force", action="store_true", help="re-index even if already indexed")
    args = ap.parse_args()
    if not args.pdf and not args.sample:
        ap.error("give a PDF path or --sample")
    ctx = create_context()
    prog = lambda f, m: print(f"  [{f:4.0%}] {m}")
    rec = ctx.manager.add_sample(progress=prog) if args.sample else ctx.manager.add_pdf_path(args.pdf, progress=prog, force=args.force)
    print(f"\nIndexed {rec.filename}: {rec.n_pages} pages, {rec.n_chunks} chunks, embedder={rec.embedder_name}, doc_id={rec.doc_id}")
    if rec.test_only_embedder:
        print("NOTE: indexed with the offline TEST embedder (multilingual-e5 unavailable) - not suitable for real evaluation.")
    for w in rec.warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    main()

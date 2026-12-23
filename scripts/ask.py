#!/usr/bin/env python
"""Ask a question from the terminal.

    python scripts/ask.py --sample "What is a hypervisor?"
    python scripts/ask.py --doc <doc_id> --mode hybrid_verified "లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?"
"""
import argparse

import _common  # noqa: F401

from textbookqa.app_context import create_context
from textbookqa.models import Mode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--doc", help="document id (see scripts/build_index.py output)")
    ap.add_argument("--sample", action="store_true", help="use the bundled sample textbook")
    ap.add_argument("--mode", default="hybrid_verified", choices=[m.value for m in Mode])
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="do not use Gemini even if a key is configured")
    args = ap.parse_args()
    ctx = create_context()
    doc_id = ctx.manager.add_sample().doc_id if args.sample else args.doc
    if not doc_id:
        docs = ctx.manager.list_documents()
        if not docs:
            ap.error("no documents indexed; use --sample or scripts/build_index.py")
        doc_id = docs[0].doc_id
    pipe = ctx.pipeline(doc_id, use_llm=not args.no_llm)
    res = pipe.answer(args.question, args.mode, args.top_k)
    print(f"\nMode: {res.mode.label} | language: {res.language} | generator: {res.generator_name} | embedder: {res.embedder_name}")
    print("\nANSWER:\n" + res.answer_text)
    if res.abstained:
        print("\nABSTAINED:", res.abstain_reason)
    if res.claims:
        print("\nCLAIM VERIFICATION:")
        for c in res.claims:
            print(f"  [{c.verdict.value}] ({c.score:.2f}) {c.claim[:90]}  -> {c.evidence_page_label or '-'}")
    if res.citations:
        print("\nCITATIONS:", "; ".join(sorted({c['label'] for c in res.citations})))
    for n in res.notes:
        print("NOTE:", n)
    print("\nTimings (ms):", {k: round(v, 1) for k, v in res.timings_ms.items()})


if __name__ == "__main__":
    main()

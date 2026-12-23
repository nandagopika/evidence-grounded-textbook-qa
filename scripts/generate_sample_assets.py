#!/usr/bin/env python
"""Regenerate the synthetic sample textbook PDF and the sample evaluation dataset.

Usage:  python scripts/generate_sample_assets.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textbookqa.sample_data.eval_questions import write_dataset  # noqa: E402
from textbookqa.sample_data.make_pdf import build_sample_pdf  # noqa: E402


def main() -> None:
    pdf = build_sample_pdf(ROOT / "data" / "sample" / "sample_cloud_computing.pdf")
    ds = write_dataset(ROOT / "data" / "sample" / "eval_dataset_sample.json")
    print(f"Wrote {pdf} ({pdf.stat().st_size // 1024} KB)")
    print(f"Wrote {ds}")


if __name__ == "__main__":
    main()

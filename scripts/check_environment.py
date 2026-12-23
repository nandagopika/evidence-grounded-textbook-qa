#!/usr/bin/env python
"""Dependency and environment check. Run this first:  python scripts/check_environment.py"""
import importlib
import platform
import sys

import _common  # noqa: F401  (sets sys.path)
from _common import ROOT

REQUIRED = [("pymupdf", "PyMuPDF"), ("faiss", "faiss-cpu"), ("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"),
            ("matplotlib", "matplotlib"), ("streamlit", "streamlit"), ("google.genai", "google-genai"), ("dotenv", "python-dotenv"), ("pytest", "pytest")]
OPTIONAL = [("sentence_transformers", "sentence-transformers (needed for multilingual-e5)"), ("torch", "torch")]


def check(mod: str):
    try:
        m = importlib.import_module(mod)
        return True, getattr(m, "__version__", getattr(m, "VersionBind", "installed"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.platform()}")
    if sys.version_info < (3, 10):
        print("WARNING: Python 3.10+ is required (3.12 recommended).")
    ok_all = True
    print("\nRequired packages:")
    for mod, label in REQUIRED:
        ok, info = check(mod)
        ok_all &= ok
        print(f"  [{'OK' if ok else 'MISSING'}] {label}: {info}")
    print("\nOptional / model packages:")
    st_ok = True
    for mod, label in OPTIONAL:
        ok, info = check(mod)
        st_ok &= ok
        print(f"  [{'OK' if ok else 'MISSING'}] {label}: {info}")
    from textbookqa.config import load_settings

    s = load_settings()
    print("\nConfiguration:")
    print(f"  GEMINI_API_KEY set: {s.has_gemini_key}   (value is never printed)")
    print(f"  Gemini model chain: {', '.join(s.gemini_models)}")
    print(f"  Embedding backend: {s.embedding_backend}   model: {s.embedding_model}")
    print(f"  Data dir: {s.data_dir}")
    print("\nTextbookqa package imports:")
    for sub in ["config", "ingestion.pdf_extractor", "ingestion.chunker", "indexing.embeddings", "indexing.index_manager", "retrieval.retriever",
                "generation.llm", "generation.generators", "verification.verifier", "pipelines.qa_pipeline", "evaluation.runner", "documents.manager"]:
        ok, info = check(f"textbookqa.{sub}")
        ok_all &= ok
        print(f"  [{'OK' if ok else 'FAIL'}] textbookqa.{sub}" + ("" if ok else f" -> {info}"))
    if not st_ok:
        print("\nNOTE: sentence-transformers/torch are missing, so multilingual-e5 cannot load. The app will fall back to the offline TEST embedder.")
    print("\nResult:", "ALL REQUIRED CHECKS PASSED" if ok_all else "SOME REQUIRED CHECKS FAILED - run: pip install -r requirements.txt")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())

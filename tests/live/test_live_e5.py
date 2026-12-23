"""LIVE tests - need `pip install sentence-transformers` and internet access to download multilingual-e5-base (~1 GB).
NOT executed by the project author (the build sandbox could not reach huggingface.co).

    RUN_LIVE_TESTS=1 pytest -m live tests/live/test_live_e5.py
"""
import os

import numpy as np
import pytest

from textbookqa.indexing.embeddings import E5Embedder

pytestmark = pytest.mark.live

if os.environ.get("RUN_LIVE_TESTS") != "1":
    pytest.skip("set RUN_LIVE_TESTS=1 to run live tests", allow_module_level=True)


@pytest.fixture(scope="module")
def e5():
    pytest.importorskip("sentence_transformers")
    return E5Embedder("intfloat/multilingual-e5-base")


def test_dimension_and_normalisation(e5):
    assert e5.dim == 768
    v = e5.embed_passages(["Cloud computing provides on-demand resources."])
    assert v.shape == (1, 768) and abs(float(np.linalg.norm(v[0])) - 1.0) < 1e-3


def test_cross_lingual_telugu_query_prefers_the_relevant_english_passage(e5):
    q = e5.embed_queries(["క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?"])[0]
    good, bad = e5.embed_passages(["Cloud computing is a model for on-demand network access to shared computing resources.",
                                   "Spot instances use spare capacity at deep discounts."])
    assert q @ good > q @ bad


def test_sample_textbook_retrieval_with_real_embeddings(e5, sample_pdf, settings):
    from textbookqa.indexing.index_manager import build_index
    from textbookqa.ingestion.pdf_extractor import extract_pdf
    from textbookqa.evaluation.dataset import load_dataset
    from textbookqa.pipelines.factory import build_pipeline
    from conftest import SAMPLE_DATASET
    idx = build_index(extract_pdf(sample_pdf), e5, settings)
    p = build_pipeline(idx, settings, use_llm=False)
    ds = load_dataset(SAMPLE_DATASET)
    hits = 0
    answerable = [q for q in ds.questions if q.answerable]
    for q in answerable:
        pages = {pg for rc in p.retriever.retrieve(p.query_processor.process(q.question), "hybrid", 3) for pg in rc.chunk.pages}
        hits += bool(pages & set(q.gold_pages))
    assert hits / len(answerable) >= 0.9

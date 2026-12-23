"""System status, configuration help and honest limitations."""
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

import common  # noqa: E402

st.set_page_config(page_title="Status", page_icon="ℹ️", layout="wide")
ctx, record, api_key, use_llm = common.sidebar(require_document=False)
s = ctx.settings
st.title("ℹ️ System status")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Components")
    st.markdown(f"- Embedder: `{ctx.embedder.name}` ({'**TEST-ONLY stand-in**' if ctx.embedder.is_test_only else 'production model'})")
    if ctx.embedder_fallback_reason:
        st.warning(f"Fell back from `{s.embedding_model}`: {ctx.embedder_fallback_reason}")
    st.markdown(f"- Gemini: {'configured (' + ', '.join(s.gemini_models) + ')' if api_key else 'not configured - offline extractive mode'}")
    st.markdown(f"- Python {platform.python_version()}, data dir `{s.data_dir}`")
    st.markdown(f"- Indexed documents: {len(ctx.manager.list_documents())}")
with c2:
    st.subheader("Retrieval and verification settings")
    st.json({"top_k": s.top_k, "candidate_k": s.candidate_k, "rrf_k": s.rrf_k, "min_query_coverage": s.min_query_coverage,
             "min_dense_similarity": s.min_dense_similarity, "supported_threshold": s.supported_threshold,
             "partial_threshold": s.partial_threshold, "min_supported_ratio": s.min_supported_ratio,
             "chunk_max_words": s.chunk_max_words, "chunk_overlap_words": s.chunk_overlap_words})
st.subheader("How to enable the full system")
st.markdown("""
1. **Gemini**: create a key in Google AI Studio, put `GEMINI_API_KEY=...` in your `.env` (or hosting provider's *secrets*), restart.
2. **multilingual-e5**: `pip install -r requirements.txt` (installs sentence-transformers/torch); the model (~1 GB) downloads on first start.
3. Re-upload documents indexed with a different embedder (the Documents page flags them).
""")
st.subheader("Known limitations")
st.markdown("""
- PDFs must contain a text layer (no OCR). Tables/figures are not interpreted; two-column layouts rely on PyMuPDF reading order.
- Offline mode (no Gemini) answers by extracting sentences from the book; Telugu *answers* need Gemini (Telugu *questions* work offline for glossary terms only).
- The lexical claim verifier is conservative about paraphrase; with Gemini the LLM verifier is used and its quotes are validated against the passages.
- Telugu answers are translations of the verified English answer; the translation itself is not verified.
- Insufficient-evidence thresholds are uncalibrated defaults - calibrate with `scripts/calibrate_thresholds.py` on your own data.
""")

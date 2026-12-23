"""Upload and manage textbooks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common  # noqa: E402
from textbookqa.ingestion.pdf_extractor import PDFExtractionError  # noqa: E402

st.set_page_config(page_title="Documents", page_icon="📚", layout="wide")
ctx, record, api_key, use_llm = common.sidebar(require_document=False)
st.title("📚 Documents")
st.write("Upload a **text-based** PDF textbook (scanned image-only PDFs have no text layer; OCR is not included).")

up = st.file_uploader("PDF file", type=["pdf"], accept_multiple_files=False)
c1, c2 = st.columns([1, 3])
if up is not None and c1.button("Index this PDF", type="primary"):
    bar = st.progress(0.0, text="Starting ...")
    try:
        rec = ctx.manager.add_pdf(up.getvalue(), up.name, progress=lambda f, m: bar.progress(min(1.0, f), text=m))
        common.clear_pipeline_cache()
        st.session_state["doc_id"] = rec.doc_id
        st.success(f"Indexed **{rec.filename}**: {rec.n_pages} pages -> {rec.n_chunks} chunks.")
        for w in rec.warnings:
            st.warning(w)
    except PDFExtractionError as exc:
        bar.empty()
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001
        bar.empty()
        st.error(f"Indexing failed ({type(exc).__name__}). See the log file for details.")
        import logging
        logging.getLogger("textbookqa.app").exception("Indexing failed")
if c2.button("Load bundled sample textbook (synthetic)"):
    with st.spinner("Indexing sample ..."):
        rec = ctx.manager.add_sample()
    common.clear_pipeline_cache()
    st.session_state["doc_id"] = rec.doc_id
    st.success("Sample textbook is ready.")

st.subheader("Indexed documents")
docs = ctx.manager.list_documents()
if not docs:
    st.info("Nothing indexed yet.")
else:
    st.dataframe(pd.DataFrame([{"File": d.filename, "Pages": d.n_pages, "Chunks": d.n_chunks, "Embedder": d.embedder_name,
                                "Compatible with active embedder": "yes" if d.compatible else "NO - re-upload", "Indexed (UTC)": d.created_at,
                                "ID": d.doc_id} for d in docs]), hide_index=True)
    for d in docs:
        with st.expander(f"{d.filename}  ({d.doc_id})"):
            for w in d.warnings:
                st.warning(w)
            if d.compatible:
                idx = ctx.manager.load(d.doc_id)
                st.write("Preview of the first chunks (section, pages):")
                st.dataframe(pd.DataFrame([{"Chunk": c.index, "Pages": c.pages_label(), "Words": c.n_words, "Section": c.section[-60:], "Text": c.text[:140]} for c in idx.chunks[:12]]), hide_index=True)
            if st.button("Delete this document", key=f"del{d.doc_id}"):
                ctx.manager.delete(d.doc_id)
                common.clear_pipeline_cache()
                st.rerun()

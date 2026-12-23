"""Ask a question about the selected textbook (English or Telugu)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import common  # noqa: E402
from textbookqa.models import Mode  # noqa: E402
from textbookqa.pipelines.qa_pipeline import PipelineUnavailableError  # noqa: E402

st.set_page_config(page_title="Evidence-Grounded Textbook QA", page_icon="📘", layout="wide")
ctx, record, api_key, use_llm = common.sidebar()

st.title("📘 Evidence-Grounded Textbook Question Answering")
st.caption("Retrieval-Augmented Generation with page-level citations, claim-level verification and refusal when the textbook does not contain the answer. Ask in English or తెలుగు.")

if record is None:
    st.info("Upload your textbook on the **Documents** page, or index the bundled synthetic sample to try the app right now.")
    if st.button("Load the sample textbook (synthetic, for testing)"):
        with st.spinner("Indexing sample textbook ..."):
            ctx.manager.add_sample()
        common.clear_pipeline_cache()
        st.rerun()
    st.stop()

if "synthetic" in record.filename.lower() or record.filename == "sample_cloud_computing.pdf":
    st.info("You are using the **synthetic sample textbook** (written for software testing). Answers here are not research results.")

pipeline = common.get_pipeline(record.doc_id, use_llm, api_key)
available = pipeline.available_modes
left, right = st.columns([3, 1])
with right:
    mode = st.selectbox("System", [m for m in Mode if m in available], index=len(available) - 1, format_func=lambda m: m.label,
                        help="Compare the four systems from the evaluation. 'Gemini without RAG' needs an API key.")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 10, ctx.settings.top_k)
    if Mode.NO_RAG not in available:
        st.caption("'Gemini without RAG' appears when a Gemini key is configured.")
with left:
    lang = st.radio("Example questions", list(common.SAMPLE_QUESTIONS), horizontal=True)
    cols = st.columns(2)
    for i, q in enumerate(common.SAMPLE_QUESTIONS[lang]):
        if cols[i % 2].button(q, key=f"ex{i}"):
            st.session_state["question"] = q
    question = st.text_area("Your question", key="question", height=90, placeholder="e.g. What is a hypervisor?  /  హైపర్‌వైజర్ అంటే ఏమిటి?")
    ask = st.button("Ask", type="primary")

if ask:
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Retrieving evidence and generating a verified answer ..."):
            try:
                st.session_state["last_result"] = pipeline.answer(question, mode, top_k)
            except PipelineUnavailableError as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001 - show a friendly error, details go to the log
                st.error(f"Something went wrong while answering: {type(exc).__name__}. Details were written to the log file.")
                import logging
                logging.getLogger("textbookqa.app").exception("Answering failed")

res = st.session_state.get("last_result")
if res is not None:
    st.divider()
    st.markdown(f"**Question:** {res.question}  \n<small>System: {res.mode.label} | detected language: {res.language}</small>", unsafe_allow_html=True)
    common.render_result(res)

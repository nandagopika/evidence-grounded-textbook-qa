"""Compare dense (FAISS), sparse (BM25) and hybrid (RRF) retrieval side by side."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common  # noqa: E402
from textbookqa.evaluation.dataset import DatasetError, load_dataset  # noqa: E402
from textbookqa.evaluation.metrics import chunk_is_relevant, precision_at_k, recall_at_k_pages, reciprocal_rank  # noqa: E402
from textbookqa.evaluation.runner import evaluate_retrieval  # noqa: E402
from textbookqa.textutils import content_terms  # noqa: E402

st.set_page_config(page_title="Retrieval comparison", page_icon="🔎", layout="wide")
ctx, record, api_key, use_llm = common.sidebar()
st.title("🔎 Retrieval comparison dashboard")
st.write("See what **dense semantic search (FAISS)**, **keyword search (BM25)** and **hybrid Reciprocal Rank Fusion** each retrieve for the same question.")
if record is None:
    st.stop()
pipeline = common.get_pipeline(record.doc_id, use_llm, api_key)

q = st.text_input("Question", value=st.session_state.get("cmp_q", "What is the difference between Type 1 and Type 2 hypervisors?"))
c1, c2 = st.columns(2)
top_k = c1.slider("Top-k", 1, 10, 5)
gold_text = c2.text_input("Optional: gold PDF pages (comma-separated) to compute P@K / R@K / MRR", value="")

if q.strip():
    st.session_state["cmp_q"] = q
    pq = pipeline.query_processor.process(q)
    results = pipeline.retriever.compare(pq, top_k)
    if pq.language == "te":
        st.caption(f"Telugu question: dense search uses the original Telugu; BM25 uses `{pq.sparse_text}` (translation via {pq.translation_method}).")
    names = {"dense": "Dense (FAISS, cosine)", "sparse": "Sparse (BM25)", "hybrid": "Hybrid (RRF)"}
    cols = st.columns(3)
    for col, m in zip(cols, ["dense", "sparse", "hybrid"]):
        with col:
            st.subheader(names[m])
            st.dataframe(pd.DataFrame([{"Rank": r.rank, "Pages": r.chunk.pages_label(), "Score": round(r.score, 4), "Section": r.chunk.section[-38:], "Text": r.chunk.text[:90] + "..."} for r in results[m]]), hide_index=True)
    st.subheader("Rank of each chunk under every method")
    allc = {}
    for m, lst in results.items():
        for r in lst:
            row = allc.setdefault(r.chunk_id, {"Pages": r.chunk.pages_label(), "Section": r.chunk.section[-40:], "Dense rank": None, "BM25 rank": None, "Hybrid rank": None, "RRF score": None})
            if m == "dense": row["Dense rank"] = r.rank
            if m == "sparse": row["BM25 rank"] = r.rank
            if m == "hybrid": row["Hybrid rank"], row["RRF score"] = r.rank, round(r.score, 4)
    rank_df = pd.DataFrame(allc.values())
    st.dataframe(rank_df.sort_values("Hybrid rank", na_position="last"), hide_index=True)
    st.caption("RRF score = sum over rankers of 1/(k + rank), k=%d. A chunk found by both rankers rises above chunks found by only one." % ctx.settings.rrf_k)

    if gold_text.strip():
        try:
            gold = [int(x) for x in gold_text.replace(";", ",").split(",") if x.strip()]
            rows = []
            for m, lst in results.items():
                rel = [chunk_is_relevant(r.chunk, gold) for r in lst]
                rows.append({"Method": names[m], f"Precision@{top_k}": round(precision_at_k(rel, top_k), 3),
                             f"Recall@{top_k}": round(recall_at_k_pages([r.chunk.pages for r in lst], gold, top_k), 3), "MRR": round(reciprocal_rank(rel), 3)})
            st.subheader("Metrics for this question")
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        except ValueError:
            st.error("Gold pages must be whole numbers like `8, 9`.")

    if results["sparse"]:
        top = results["sparse"][0]
        contrib = pipeline.index.bm25.explain(content_terms(pq.sparse_text), top.chunk.index)
        if contrib:
            with st.expander("Why did BM25 rank its top result first? (per-term score contributions)"):
                st.bar_chart(pd.Series(contrib, name="BM25 contribution"))

st.divider()
st.subheader("Dataset-level retrieval comparison")
st.write("Runs all three retrievers over an annotated dataset (answerable questions with gold pages).")
src = st.radio("Dataset", ["Bundled synthetic sample", "Upload my own (.json / .csv)"], horizontal=True)
ds = None
if src.startswith("Bundled"):
    ds = load_dataset(common.ROOT / "data" / "sample" / "eval_dataset_sample.json")
    st.warning("Synthetic sample dataset - numbers below only demonstrate the dashboard and are not research results.")
else:
    up = st.file_uploader("Dataset", type=["json", "csv"], key="cmp_ds")
    if up is not None:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.getvalue())
        try:
            ds = load_dataset(tmp.name)
        except DatasetError as exc:
            st.error(str(exc))
if ds is not None and st.button("Run retrieval comparison"):
    with st.spinner("Evaluating retrieval ..."):
        per_q, summ = evaluate_retrieval(ds, pipeline)
    if summ.empty:
        st.info("No answerable questions with gold pages in this dataset.")
    else:
        st.dataframe(summ.round(3), hide_index=True)
        st.bar_chart(summ.set_index("method")[["p@1", "p@3", "p@5", "r@1", "r@3", "r@5", "mrr"]])
        st.download_button("Download per-question CSV", per_q.to_csv(index=False).encode("utf-8"), "retrieval_per_question.csv", "text/csv")

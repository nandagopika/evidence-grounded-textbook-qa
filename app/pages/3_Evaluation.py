"""Evaluation dashboard: run the four systems on an annotated dataset and view research metrics."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common  # noqa: E402
from textbookqa.evaluation.dataset import DatasetError, load_dataset  # noqa: E402
from textbookqa.evaluation.report import SYSTEM_LABELS, build_markdown, save_charts, save_run  # noqa: E402
from textbookqa.evaluation.runner import ALL_MODES, run_evaluation  # noqa: E402
from textbookqa.models import Mode  # noqa: E402

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
ctx, record, api_key, use_llm = common.sidebar()
st.title("📊 Evaluation dashboard")
st.write("Compare **(1) Gemini without RAG, (2) basic semantic RAG, (3) hybrid RAG, (4) hybrid RAG + claim verification** on an annotated question set.")
if record is None:
    st.stop()
pipeline = common.get_pipeline(record.doc_id, use_llm, api_key)

src = st.radio("Dataset", ["Bundled synthetic sample", "Upload my own (.json / .csv)"], horizontal=True)
ds = None
if src.startswith("Bundled"):
    ds = load_dataset(common.ROOT / "data" / "sample" / "eval_dataset_sample.json")
    st.warning("**Synthetic sample dataset** (written for software testing). Results from it are smoke-test output, **not research results**.")
    if record.filename != "sample_cloud_computing.pdf":
        st.error("The sample questions refer to the sample textbook. Select 'sample_cloud_computing.pdf' in the sidebar (Documents page -> Load sample).")
        ds = None
else:
    st.caption("Format: see docs/RESEARCH_METHODOLOGY.md. Page numbers in `gold_pages` are 1-based PDF page indices.")
    up = st.file_uploader("Dataset file", type=["json", "csv"])
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.getvalue())
        try:
            ds = load_dataset(tmp.name)
        except DatasetError as exc:
            st.error(f"Dataset problem: {exc}")

if ds is not None:
    st.write(f"**{ds.name}**: {len(ds.questions)} questions ({ds.n_answerable} answerable, {ds.n_unanswerable} unanswerable).")
    for w in ds.warnings[:5]:
        st.caption(f"Warning: {w}")
    c1, c2, c3 = st.columns(3)
    modes = c1.multiselect("Systems", [m for m in ALL_MODES], default=[m for m in ALL_MODES if m in pipeline.available_modes], format_func=lambda m: m.label)
    lang = c2.selectbox("Language filter", ["all", "en", "te"])
    limit = c3.number_input("Max questions (0 = all)", min_value=0, value=0, step=5)
    if Mode.NO_RAG not in pipeline.available_modes:
        st.caption("System 1 (Gemini without RAG) is unavailable without a Gemini API key and will be skipped.")
    if pipeline.llm is None:
        st.info("No Gemini key: systems 2-4 use the offline extractive generator. Verification/faithfulness will look near-perfect because sentences are copied from the book; use Gemini for a meaningful comparison.")
    if st.button("Run evaluation", type="primary"):
        sub = ds.subset(language=lang, limit=int(limit) or None)
        bar = st.progress(0.0, text="Running ...")
        run = run_evaluation(sub, pipeline, modes, progress=lambda d, t, m: bar.progress(d / max(t, 1), text=f"{d}/{t}  {m}"))
        bar.empty()
        st.session_state["eval_run"] = run

run = st.session_state.get("eval_run")
if run is not None:
    st.divider()
    (st.error if run.result_type == "synthetic_smoke_test" else st.info)(run.banner)
    st.caption(f"Embedder `{run.embedder_name}` | Gemini: {run.llm_name or 'not used'} | systems: {', '.join(run.modes)}")
    for k, v in run.skipped_systems.items():
        st.caption(f"Skipped `{k}`: {v}")
    s = run.summary.copy()
    s.insert(0, "System", s["system"].map(lambda x: SYSTEM_LABELS.get(x, x)))
    t1, t2, t3, t4, t5 = st.tabs(["Answer quality", "Abstention", "Retrieval & latency", "Per question", "Charts / export"])
    with t1:
        st.dataframe(s[["System", "n_questions", "correctness", "correctness_ci_low", "correctness_ci_high", "faithfulness", "unsupported_claim_rate", "citation_validity", "citation_precision", "citation_support"]].round(3), hide_index=True)
        st.caption("Correctness = key-point recall (proxy). Faithfulness = share of claims Supported by the textbook. Citation precision = cited pages that are gold pages.")
    with t2:
        st.dataframe(s[["System", "answer_rate", "abstention_precision", "abstention_recall", "abstention_f1", "false_abstention_rate"]].round(3), hide_index=True)
        st.caption("Positive class = 'should abstain' (unanswerable question).")
    with t3:
        st.dataframe(s[["System", "precision@5", "recall@5", "mrr", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms"]].round(3), hide_index=True)
        st.write("Retrieval-only comparison:")
        st.dataframe(run.retrieval_summary.round(3), hide_index=True)
        if not run.summary_by_language.empty:
            st.write("By language:")
            st.dataframe(run.summary_by_language[["system", "n_questions", "correctness", "faithfulness", "abstention_f1", "mrr"]].round(3), hide_index=True)
    with t4:
        pq = run.per_question
        sys_sel = st.selectbox("System", pq["system"].unique(), format_func=lambda x: SYSTEM_LABELS.get(x, x))
        only_bad = st.checkbox("Only problem cases (wrong abstention / low correctness)")
        d = pq[pq["system"] == sys_sel]
        if only_bad:
            d = d[(d["answerable"] & (d["abstained"] | (d["correctness"] < 0.5))) | (~d["answerable"] & ~d["abstained"])]
        st.dataframe(d[["id", "language", "answerable", "abstained", "correctness", "faithfulness", "cited_pages", "gold_pages", "question", "answer", "abstain_reason"]], hide_index=True)
    with t5:
        with tempfile.TemporaryDirectory() as tmpd:
            for p in save_charts(run, Path(tmpd)):
                st.image(p.read_bytes())
        md = build_markdown(run)
        st.download_button("Download report (Markdown)", md.encode("utf-8"), "evaluation_report.md", "text/markdown")
        st.download_button("Download per-question results (CSV)", run.per_question.to_csv(index=False).encode("utf-8"), "per_question.csv", "text/csv")
        if st.button("Save this run to the results/ folder"):
            out = save_run(run, ctx.settings.results_dir / run.started_at.replace(":", "").replace("-", ""))
            st.success(f"Saved to {out}")

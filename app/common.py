"""Shared Streamlit helpers: cached context, sidebar, result rendering."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from textbookqa import __version__  # noqa: E402
from textbookqa.app_context import AppContext, create_context  # noqa: E402
from textbookqa.models import Mode, QAResult, Verdict  # noqa: E402

VERDICT_COLOR = {Verdict.SUPPORTED: "green", Verdict.PARTIAL: "orange", Verdict.UNSUPPORTED: "red"}

SAMPLE_QUESTIONS = {
    "English": ["What is a hypervisor?", "What are the five essential characteristics of cloud computing?", "How much downtime per year does 99.99 percent availability allow?", "What is quantum computing?"],
    "తెలుగు (Telugu)": ["క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?", "లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?", "ప్రైవేట్ క్లౌడ్ మరియు పబ్లిక్ క్లౌడ్ మధ్య తేడా ఏమిటి?", "క్వాంటం కంప్యూటింగ్‌లో క్యూబిట్ అంటే ఏమిటి?"],
}


@st.cache_resource(show_spinner="Loading embedding model and indexes (first start can take a minute)...")
def get_context() -> AppContext:
    return create_context()


@st.cache_resource(show_spinner=False)
def get_pipeline(doc_id: str, use_llm: bool, api_key: str | None):
    return get_context().pipeline(doc_id, use_llm=use_llm, api_key=api_key)


def clear_pipeline_cache() -> None:
    get_pipeline.clear()


def sidebar(require_document: bool = True):
    """Render the shared sidebar. Returns (ctx, selected DocumentRecord | None, api_key | None, use_llm)."""
    ctx = get_context()
    with st.sidebar:
        st.markdown(f"### Textbook QA  \n<small>v{__version__} - evidence-grounded RAG</small>", unsafe_allow_html=True)
        if ctx.embedder.is_test_only:
            st.warning("Offline TEST embedder active (multilingual-e5 could not be loaded). Fine for trying the app; not representative of real retrieval quality.")
        else:
            st.caption(f"Embedder: `{ctx.embedder.name}`")
        with st.expander("Gemini API key (optional)", expanded=not ctx.settings.has_gemini_key and "gemini_key" not in st.session_state):
            key_in = st.text_input("Paste key (kept only in this browser session)", type="password", key="gemini_key_input")
            if key_in:
                st.session_state["gemini_key"] = key_in.strip()
            if st.session_state.get("gemini_key") and st.button("Forget key"):
                st.session_state.pop("gemini_key", None)
                clear_pipeline_cache()
                st.rerun()
            st.caption("Without a key the app uses an offline extractive answerer (English answers; Telugu answers need Gemini).")
        api_key = st.session_state.get("gemini_key") or ctx.settings.gemini_api_key
        use_llm = bool(api_key) and st.toggle("Use Gemini", value=True, help="Turn off to compare with the offline extractive generator.")
        st.caption("Gemini: " + ("**on**" if use_llm else "off (offline mode)"))
        docs = ctx.manager.list_documents()
        usable = [d for d in docs if d.compatible]
        record = None
        if usable:
            labels = {d.doc_id: f"{d.filename} ({d.n_pages} p.)" for d in usable}
            current = st.session_state.get("doc_id")
            ids = list(labels)
            sel = st.selectbox("Textbook", ids, index=ids.index(current) if current in ids else 0, format_func=lambda i: labels[i])
            st.session_state["doc_id"] = sel
            record = next(d for d in usable if d.doc_id == sel)
        elif require_document:
            st.info("No textbook yet. Go to **Documents** to upload a PDF or load the sample.")
        stale = [d for d in docs if not d.compatible]
        if stale:
            st.caption(f"{len(stale)} document(s) were indexed with a different embedder and are hidden; re-upload them on the Documents page.")
    return ctx, record, api_key, use_llm


def result_banner(res: QAResult) -> None:
    if res.abstained:
        st.warning(f"**Insufficient evidence.** {res.abstain_reason}")
    for note in res.notes:
        st.caption(f"Note: {note}")


def claims_dataframe(res: QAResult) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": c.claim_index + 1, "Claim": c.claim, "Verdict": c.verdict.value, "Score": round(c.score, 2),
        "Evidence page": c.evidence_page_label or "-", "Cited passage supports it": {True: "yes", False: "no", None: "-"}[c.cited_ok],
        "Evidence": (c.evidence_text or "")[:220], "Method": c.method,
    } for c in res.claims])


def render_result(res: QAResult) -> None:
    result_banner(res)
    if not res.abstained or res.mode is Mode.NO_RAG:
        st.markdown("#### Answer")
        st.write(res.answer_text)
        if res.language == "te" and res.answer_text != res.answer_text_en:
            with st.expander("English version that was verified"):
                st.write(res.answer_text_en)
    else:
        st.markdown("#### Answer")
        st.write(res.answer_text)
    if res.citations:
        st.markdown("#### Page-level citations")
        for c in res.citations:
            quote = f" - \"{c['quote'][:160]}\"" if c.get("quote") else ""
            st.markdown(f"- **{c['label']}** - {c['section'] or 'section n/a'}{quote}")
    if res.claims:
        st.markdown("#### Claim-level verification")
        n = len(res.claims)
        counts = {v: sum(c.verdict is v for c in res.claims) for v in Verdict}
        cols = st.columns(3)
        for col, v in zip(cols, Verdict):
            col.markdown(f":{VERDICT_COLOR[v]}[**{v.value}**]  \n{counts[v]} of {n}")
        st.dataframe(claims_dataframe(res), hide_index=True)
    if res.sufficiency is not None:
        with st.expander("Evidence-sufficiency check"):
            st.write(("Sufficient: " if res.sufficiency.sufficient else "Insufficient: ") + res.sufficiency.reason)
            st.json(res.sufficiency.signals)
    if res.retrieved:
        with st.expander(f"Retrieved passages ({len(res.retrieved)})"):
            for rc in res.retrieved:
                c = rc.chunk
                bits = [f"rank {rc.rank}", rc.chunk.pages_label(), f"{rc.method} score {rc.score:.3f}"]
                if rc.dense_rank:
                    bits.append(f"dense #{rc.dense_rank}")
                if rc.sparse_rank:
                    bits.append(f"BM25 #{rc.sparse_rank}")
                st.markdown(f"**{' | '.join(bits)}**  \n*{c.section or 'no section'}*")
                st.write(c.text)
                st.divider()
    pq = res.processed_query
    if pq is not None and pq.language == "te":
        with st.expander("Telugu query processing"):
            st.write(f"Dense retrieval used the original Telugu text: `{pq.dense_text}`")
            st.write(f"Keyword (BM25) query: `{pq.sparse_text}`  (translation via **{pq.translation_method}**)")
            if pq.unmatched_terms:
                st.write("Untranslated terms:", ", ".join(pq.unmatched_terms))
    if res.timings_ms:
        st.caption("Timings (ms): " + ", ".join(f"{k.replace('_ms', '')}={v:.0f}" for k, v in res.timings_ms.items()) + f" | generator: {res.generator_name} | embedder: {res.embedder_name}")

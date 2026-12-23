"""Run the four systems (and retrieval-only comparison) over an evaluation dataset.

Result labelling (never invent research claims)
-----------------------------------------------
Every run records which embedder, generator and dataset type were used and assigns a
``result_type``:

* ``synthetic_smoke_test``  - synthetic dataset and/or the offline test-only embedder. These numbers
  only prove the software works. They are NOT research results.
* ``user_dataset``          - a user-supplied dataset with a real embedder. Quality depends on the
  annotation; check ``limitations`` before quoting numbers.

Faithfulness protocol: every answer claim is checked against evidence located by retrieving with
the *claim text itself* from the whole textbook (identical for all four systems), so it measures
"is this claim supported by the textbook?" independently of the system's own retrieval.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from ..config import Settings
from ..indexing.index_manager import DocumentIndex
from ..logging_utils import get_logger
from ..models import Mode, ProcessedQuery, QAResult, Verdict
from ..pipelines.qa_pipeline import QAPipeline
from ..retrieval.retriever import METHODS, Retriever
from ..verification.verifier import ClaimVerifier, split_claims
from .dataset import EvalDataset, EvalQuestion
from .metrics import (
    NAN, abstention_prf, bootstrap_ci, chunk_is_relevant, hit_at_k, key_point_recall, latency_stats,
    mean_ignore_nan, precision_at_k, recall_at_k_pages, reciprocal_rank, token_f1,
)

log = get_logger("evaluation")
ProgressFn = Callable[[int, int, str], None]

ALL_MODES = [Mode.NO_RAG, Mode.SEMANTIC_RAG, Mode.HYBRID_RAG, Mode.HYBRID_VERIFIED]
RETRIEVAL_KS = (1, 3, 5, 10)


@dataclass
class EvaluationRun:
    dataset_name: str
    dataset_type: str
    textbook: str
    doc_id: str
    embedder_name: str
    embedder_test_only: bool
    llm_name: str | None
    generators: dict[str, str]
    modes: list[str]
    started_at: str
    finished_at: str
    result_type: str
    banner: str
    limitations: list[str]
    skipped_systems: dict[str, str]
    per_question: pd.DataFrame
    summary: pd.DataFrame
    summary_by_language: pd.DataFrame
    retrieval_per_question: pd.DataFrame
    retrieval_summary: pd.DataFrame
    settings_snapshot: dict = field(default_factory=dict)
    dataset_warnings: list[str] = field(default_factory=list)


def classify_run(dataset_type: str, embedder_test_only: bool, llm_name: str | None) -> tuple[str, str, list[str]]:
    limits = [
        "Answer correctness is a key-point-recall proxy and faithfulness uses a verifier (lexical unless an LLM judge is enabled); "
        "confirm with human grading or an LLM judge before publishing.",
        "Small datasets give wide confidence intervals; report n and CIs.",
    ]
    if llm_name is None:
        limits.append("No Gemini key: the offline extractive generator replaced Gemini in systems 2-4 and system 1 was skipped.")
    if dataset_type == "synthetic_sample" or embedder_test_only:
        why = []
        if dataset_type == "synthetic_sample":
            why.append("synthetic sample dataset/textbook")
        if embedder_test_only:
            why.append("offline test-only embedder (not multilingual-e5)")
        banner = ("SYNTHETIC SMOKE-TEST RESULTS - NOT RESEARCH RESULTS. These numbers only show that the software runs end to end "
                  f"({'; '.join(why)}). Do not cite them as evidence about RAG quality.")
        return "synthetic_smoke_test", banner, limits
    return "user_dataset", "Results on a user-provided dataset. Their validity depends on annotation quality and on the models used (see limitations).", limits


class AnswerEvaluator:
    """Scores one :class:`QAResult` against one :class:`EvalQuestion`."""

    def __init__(self, index: DocumentIndex, settings: Settings, verifier: ClaimVerifier, evidence_k: int = 3):
        self.index, self.settings, self.verifier = index, settings, verifier
        self.retriever = Retriever(index, settings)
        self.evidence_k = evidence_k

    def _claim_evidence(self, claim: str):
        pq = ProcessedQuery(claim, "en", claim, claim, claim)
        return self.retriever.retrieve(pq, "hybrid", self.evidence_k)

    def evaluate(self, q: EvalQuestion, res: QAResult) -> dict:
        row: dict = {}
        answered = not res.abstained
        claims = split_claims([s.text for s in res.sentences]) if answered else []
        n_sup = n_part = n_uns = 0
        for claim in claims:
            ev = self._claim_evidence(claim)
            v = self.verifier.verify([claim], ev)[0].verdict
            n_sup += v is Verdict.SUPPORTED
            n_part += v is Verdict.PARTIAL
            n_uns += v is Verdict.UNSUPPORTED
        n = len(claims)
        row.update(n_claims=n, n_supported=n_sup, n_partial=n_part, n_unsupported=n_uns,
                   faithfulness=(n_sup / n) if n else NAN, supported_or_partial=((n_sup + n_part) / n) if n else NAN)

        # citations
        report = res.citation_report
        row["citation_validity"] = report.validity if (report and report.total_citations) else NAN
        cited_pages = {c["pdf_page"] for c in res.citations}
        gold = set(q.gold_pages)
        row["citation_precision"] = (len(cited_pages & gold) / len(cited_pages)) if (cited_pages and gold and q.answerable) else NAN
        row["citation_support"] = NAN
        if answered and res.retrieved and any(s.passage_ids for s in res.sentences):
            by_pid = {rc.passage_id: rc.chunk_id for rc in res.retrieved}
            sents = [s for s in res.sentences if len(s.text.split()) >= 3]
            cited = [{by_pid[p] for p in s.passage_ids if p in by_pid} for s in sents]
            checks = [c.cited_ok for c in self.verifier.verify([s.text for s in sents], res.retrieved, cited) if c.cited_ok is not None]
            if checks:
                row["citation_support"] = sum(checks) / len(checks)

        # answer correctness (answerable questions only; abstaining on an answerable question scores 0)
        if q.answerable:
            kp = key_point_recall(res.answer_text_en, q.key_points) if (answered and q.key_points) else (0.0 if q.key_points else NAN)
            row["correctness"] = kp
            row["token_f1"] = token_f1(res.answer_text_en, q.reference_answer) if (answered and q.reference_answer) else (0.0 if q.reference_answer else NAN)
        else:
            row["correctness"] = row["token_f1"] = NAN

        # retrieval metrics of the system's own retrieved list
        for k in (1, 3, 5):
            row[f"p@{k}"] = row[f"r@{k}"] = NAN
        row["mrr"] = row["hit@5"] = NAN
        if q.answerable and q.gold_pages and res.retrieved:
            rel = [chunk_is_relevant(rc.chunk, q.gold_pages) for rc in res.retrieved]
            for k in (1, 3, 5):
                row[f"p@{k}"] = precision_at_k(rel, k)
                row[f"r@{k}"] = recall_at_k_pages([rc.chunk.pages for rc in res.retrieved], q.gold_pages, k)
            row["mrr"] = reciprocal_rank(rel)
            row["hit@5"] = hit_at_k(rel, 5)
        return row


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system, g in df.groupby("system", sort=False):
        ans = g[g["answerable"]]
        non_abstained = g[~g["abstained"]]
        prf = abstention_prf((~g["answerable"]).tolist(), g["abstained"].tolist())
        total_claims = non_abstained["n_claims"].sum()
        lo, hi = bootstrap_ci(ans["correctness"].tolist())
        lat = latency_stats(g["latency_ms"].tolist())
        rows.append({
            "system": system, "n_questions": len(g), "n_answerable": len(ans), "n_unanswerable": len(g) - len(ans),
            "answer_rate": 1 - g["abstained"].mean(),
            "abstention_precision": prf["precision"], "abstention_recall": prf["recall"], "abstention_f1": prf["f1"],
            "false_abstention_rate": ans["abstained"].mean() if len(ans) else NAN,
            "correctness": mean_ignore_nan(ans["correctness"]), "correctness_ci_low": lo, "correctness_ci_high": hi,
            "token_f1": mean_ignore_nan(ans["token_f1"]),
            "faithfulness": mean_ignore_nan(non_abstained["faithfulness"]),
            "unsupported_claim_rate": (non_abstained["n_unsupported"].sum() / total_claims) if total_claims else NAN,
            "citation_validity": mean_ignore_nan(g["citation_validity"]),
            "citation_precision": mean_ignore_nan(ans["citation_precision"]),
            "citation_support": mean_ignore_nan(g["citation_support"]),
            "precision@5": mean_ignore_nan(ans["p@5"]), "recall@5": mean_ignore_nan(ans["r@5"]), "mrr": mean_ignore_nan(ans["mrr"]),
            "latency_mean_ms": lat["mean_ms"], "latency_p50_ms": lat["p50_ms"], "latency_p95_ms": lat["p95_ms"],
            "n_errors": int(g["error"].astype(bool).sum()),
        })
    return pd.DataFrame(rows)


def evaluate_retrieval(dataset: EvalDataset, pipeline: QAPipeline, ks=RETRIEVAL_KS, progress: ProgressFn | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrieval-only comparison: dense vs BM25 vs hybrid RRF on answerable questions with gold pages."""
    qs = [q for q in dataset.questions if q.answerable and q.gold_pages]
    max_k = max(ks)
    rows = []
    for i, q in enumerate(qs):
        pq = pipeline.query_processor.process(q.question)
        for method in METHODS:
            pipeline.index._qcache = type(pipeline.index._qcache)(512)  # cold query-embedding cache => fair latency
            t = time.perf_counter()
            res = pipeline.retriever.retrieve(pq, method, max_k)
            ms = (time.perf_counter() - t) * 1000
            rel = [chunk_is_relevant(rc.chunk, q.gold_pages) for rc in res]
            pages = [rc.chunk.pages for rc in res]
            row = {"id": q.id, "language": q.language, "method": method, "latency_ms": ms, "mrr": reciprocal_rank(rel)}
            for k in ks:
                row[f"p@{k}"] = precision_at_k(rel, k)
                row[f"r@{k}"] = recall_at_k_pages(pages, q.gold_pages, k)
                row[f"hit@{k}"] = hit_at_k(rel, k)
            rows.append(row)
        if progress:
            progress(i + 1, len(qs), f"retrieval {q.id}")
    per_q = pd.DataFrame(rows)
    if per_q.empty:
        return per_q, pd.DataFrame()
    agg = per_q.groupby("method", sort=False).agg(
        n=("id", "count"), mrr=("mrr", "mean"), latency_mean_ms=("latency_ms", "mean"),
        latency_p95_ms=("latency_ms", lambda s: float(s.quantile(0.95))),
        **{f"p@{k}": (f"p@{k}", "mean") for k in ks}, **{f"r@{k}": (f"r@{k}", "mean") for k in ks}, **{f"hit@{k}": (f"hit@{k}", "mean") for k in ks},
    ).reset_index()
    return per_q, agg


def run_evaluation(
    dataset: EvalDataset,
    pipeline: QAPipeline,
    modes: list[Mode] | None = None,
    verifier: ClaimVerifier | None = None,
    progress: ProgressFn | None = None,
) -> EvaluationRun:
    """Evaluate the selected systems on ``dataset``. Systems that are unavailable are skipped (and reported)."""
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    modes = modes or list(ALL_MODES)
    skipped: dict[str, str] = {}
    runnable: list[Mode] = []
    for m in modes:
        if m is Mode.NO_RAG and pipeline.no_rag is None:
            skipped[m.value] = "requires a Gemini API key (GEMINI_API_KEY)"
        else:
            runnable.append(m)
    evaluator = AnswerEvaluator(pipeline.index, pipeline.settings, verifier or pipeline.lexical_verifier)
    total = len(runnable) * len(dataset.questions)
    done = 0
    rows = []
    for mode in runnable:
        for q in dataset.questions:
            error = ""
            try:
                res = pipeline.answer(q.question, mode, translate_answer=False)
            except Exception as exc:  # noqa: BLE001 - one bad question must not abort the run
                log.exception("Question %s failed in %s", q.id, mode.value)
                error = f"{type(exc).__name__}: {str(exc)[:160]}"
                res = QAResult(q.question, mode, q.language, "", "", abstained=True, abstain_reason=error)
            row = {"system": mode.value, "id": q.id, "language": q.language, "category": q.category, "answerable": q.answerable,
                   "question": q.question, "abstained": res.abstained, "abstain_reason": res.abstain_reason,
                   "answer": res.answer_text_en, "error": error, "generator": res.generator_name,
                   "latency_ms": res.timings_ms.get("total_ms", NAN), "retrieval_ms": res.timings_ms.get("retrieval_ms", NAN),
                   "cited_pages": ",".join(str(c["pdf_page"]) for c in res.citations), "gold_pages": ",".join(map(str, q.gold_pages))}
            row.update(evaluator.evaluate(q, res))
            rows.append(row)
            done += 1
            if progress:
                progress(done, total, f"{mode.value}: {q.id}")
    per_q = pd.DataFrame(rows)
    summary = _summarize(per_q) if not per_q.empty else pd.DataFrame()
    by_lang = pd.concat([_summarize(g.assign(system=g["system"] + " [" + lang + "]")).assign(language=lang) for lang, g in per_q.groupby("language")], ignore_index=True) if not per_q.empty else pd.DataFrame()
    r_per_q, r_summary = evaluate_retrieval(dataset, pipeline)
    llm_name = getattr(pipeline.llm, "name", None) if pipeline.llm is not None else None
    emb = pipeline.index.embedder
    result_type, banner, limits = classify_run(dataset.dataset_type, bool(getattr(emb, "is_test_only", False)), llm_name)
    s = pipeline.settings
    return EvaluationRun(
        dataset_name=dataset.name, dataset_type=dataset.dataset_type, textbook=dataset.textbook or pipeline.index.meta.filename,
        doc_id=pipeline.index.doc_id, embedder_name=emb.name, embedder_test_only=bool(getattr(emb, "is_test_only", False)),
        llm_name=llm_name, generators={"grounded": pipeline.grounded.name, "no_rag": pipeline.no_rag.name if pipeline.no_rag else "n/a"},
        modes=[m.value for m in runnable], started_at=started, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        result_type=result_type, banner=banner, limitations=limits, skipped_systems=skipped, per_question=per_q, summary=summary,
        summary_by_language=by_lang, retrieval_per_question=r_per_q, retrieval_summary=r_summary,
        settings_snapshot={"top_k": s.top_k, "candidate_k": s.candidate_k, "rrf_k": s.rrf_k, "dense_weight": s.dense_weight,
                           "sparse_weight": s.sparse_weight, "min_query_coverage": s.min_query_coverage,
                           "min_dense_similarity": s.min_dense_similarity, "supported_threshold": s.supported_threshold,
                           "partial_threshold": s.partial_threshold, "min_supported_ratio": s.min_supported_ratio,
                           "chunk_params": pipeline.index.meta.chunk_params},
        dataset_warnings=list(dataset.warnings),
    )

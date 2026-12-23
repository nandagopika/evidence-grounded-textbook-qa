import json

import pandas as pd
import pymupdf
import pytest

from conftest import SAMPLE_DATASET
from textbookqa.config import load_settings
from textbookqa.documents.manager import DocumentManager
from textbookqa.evaluation.calibration import calibrate
from textbookqa.evaluation.dataset import load_dataset
from textbookqa.evaluation.report import build_markdown, save_run
from textbookqa.evaluation.runner import classify_run, run_evaluation
from textbookqa.indexing.embeddings import OfflineHashingEmbedder
from textbookqa.indexing.index_manager import IndexMismatchError, build_index, load_index, save_index
from textbookqa.ingestion.pdf_extractor import PDFExtractionError
from textbookqa.models import Mode
from textbookqa.pipelines.factory import build_pipeline


@pytest.fixture()
def manager(tmp_path):
    s = load_settings(env={"DATA_DIR": str(tmp_path / "d"), "RESULTS_DIR": str(tmp_path / "r"), "LOG_DIR": str(tmp_path / "l")}, load_env_file=False)
    return DocumentManager(s, OfflineHashingEmbedder())


# ------------------------------------------------------------------ persistence / manager
def test_index_roundtrip_gives_identical_search_results(index, embedder, tmp_path):
    save_index(index, tmp_path / "ix")
    again = load_index(tmp_path / "ix", embedder)
    assert [c.chunk_id for c in again.chunks] == [c.chunk_id for c in index.chunks]
    assert again.dense_search("What is a hypervisor?", 5) == index.dense_search("What is a hypervisor?", 5)
    assert again.sparse_search(["hypervisor"], 5) == index.sparse_search(["hypervisor"], 5)
    assert again.chunks[0].sentences[0].page == index.chunks[0].sentences[0].page


def test_loading_an_index_built_with_another_embedder_is_refused(index, tmp_path):
    save_index(index, tmp_path / "ix")
    with pytest.raises(IndexMismatchError, match="Re-index"):
        load_index(tmp_path / "ix", OfflineHashingEmbedder(512))
    (tmp_path / "ix" / "chunks.jsonl").write_text("", encoding="utf-8")
    with pytest.raises((IndexMismatchError, FileNotFoundError)):
        load_index(tmp_path / "ix", OfflineHashingEmbedder())


def test_manager_add_list_reuse_and_delete(manager, sample_pdf):
    seen = []
    rec = manager.add_pdf(sample_pdf.read_bytes(), "sample.pdf", progress=lambda f, m: seen.append(f))
    assert rec.n_pages == 20 and rec.n_chunks >= 25 and rec.compatible and rec.test_only_embedder and seen[-1] == 1.0
    assert [r.doc_id for r in manager.list_documents()] == [rec.doc_id]
    assert (manager.settings.upload_dir / f"{rec.doc_id}.pdf").exists()
    created = manager.list_documents()[0].created_at
    again = manager.add_pdf(sample_pdf.read_bytes(), "renamed.pdf")                 # same bytes -> reused, not re-indexed
    assert again.doc_id == rec.doc_id and manager.list_documents()[0].created_at == created
    assert len(manager.load(rec.doc_id).chunks) == rec.n_chunks
    assert manager.delete(rec.doc_id) and manager.list_documents() == [] and not manager.delete(rec.doc_id)


def test_manager_flags_documents_from_a_different_embedder(manager, sample_pdf):
    rec = manager.add_pdf(sample_pdf.read_bytes(), "s.pdf")
    other = DocumentManager(manager.settings, OfflineHashingEmbedder(512))
    assert other.list_documents()[0].compatible is False
    with pytest.raises(IndexMismatchError):
        other.load(rec.doc_id)
    assert other.add_pdf(sample_pdf.read_bytes(), "s.pdf").compatible                 # re-uploading re-indexes with the active embedder


def test_manager_rejects_bad_uploads_with_clear_messages(manager):
    for data, msg in [(b"", "empty"), (b"not a pdf", "PDF"), (b"%PDF-1.4 broken", "open")]:
        with pytest.raises(PDFExtractionError, match=msg):
            manager.add_pdf(data, "x.pdf")
    blank = pymupdf.open()
    blank.new_page()
    with pytest.raises(PDFExtractionError, match="scanned"):
        manager.add_pdf(blank.tobytes(), "blank.pdf")
    assert manager.list_documents() == []                                              # nothing half-indexed is left behind


def test_add_sample_builds_pdf_when_missing(manager):
    assert not (manager.settings.sample_dir / "sample_cloud_computing.pdf").exists()
    rec = manager.add_sample()
    assert rec.filename == "sample_cloud_computing.pdf" and rec.n_pages == 20


# ------------------------------------------------------------------ evaluation runner
@pytest.fixture(scope="module")
def offline_run(index, settings):
    p = build_pipeline(index, settings, use_llm=False)
    return run_evaluation(load_dataset(SAMPLE_DATASET), p)


def test_run_structure_labels_and_skips(offline_run):
    run = offline_run
    assert run.result_type == "synthetic_smoke_test" and "NOT RESEARCH RESULTS" in run.banner and run.embedder_test_only
    assert run.modes == ["semantic_rag", "hybrid_rag", "hybrid_verified"] and "no_rag" in run.skipped_systems and "GEMINI_API_KEY" in run.skipped_systems["no_rag"]
    assert len(run.per_question) == 3 * 52 and set(run.summary["system"]) == set(run.modes)
    for col in ["correctness", "faithfulness", "unsupported_claim_rate", "citation_validity", "citation_precision", "abstention_precision", "abstention_recall", "abstention_f1", "precision@5", "recall@5", "mrr", "latency_mean_ms"]:
        assert col in run.summary.columns


def test_metric_values_are_in_range_and_consistent(offline_run):
    s = offline_run.summary
    for col in ["correctness", "faithfulness", "citation_precision", "abstention_precision", "abstention_recall", "abstention_f1", "mrr", "answer_rate"]:
        assert s[col].dropna().between(0, 1).all(), col
    assert (s["n_answerable"] == 39).all() and (s["n_unanswerable"] == 13).all() and (s["n_errors"] == 0).all()
    pq = offline_run.per_question
    ans = pq[(pq.system == "hybrid_verified") & pq.answerable & ~pq.abstained]
    assert (ans["n_claims"] == ans["n_supported"] + ans["n_partial"] + ans["n_unsupported"]).all()
    d = s.set_index("system").loc["hybrid_verified"]
    assert d["abstention_f1"] > 0.8                                                    # smoke-level sanity only


def test_retrieval_comparison_has_all_three_methods_and_metrics(offline_run):
    r = offline_run.retrieval_summary.set_index("method")
    assert list(r.index) == ["dense", "sparse", "hybrid"] and (r["n"] == 39).all()
    assert (r[["p@1", "p@3", "p@5", "p@10", "r@1", "r@5", "mrr", "hit@3"]] <= 1).all().all() and (r["latency_mean_ms"] > 0).all()
    assert (r["r@10"] >= r["r@1"]).all()                                               # recall can only grow with K


def test_per_language_summary_and_saved_artifacts(offline_run, tmp_path):
    assert set(offline_run.summary_by_language["language"]) == {"en", "te"}
    out = save_run(offline_run, tmp_path / "run")
    names = {p.name for p in out.iterdir()}
    assert {"report.md", "summary.json", "per_question.csv", "summary.csv", "retrieval_summary.csv", "answer_quality.png", "retrieval.png", "README_RESULTS.md"} <= names
    meta = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert meta["result_type"] == "synthetic_smoke_test" and meta["summary"] and "NOT RESEARCH RESULTS" in meta["banner"]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert md.startswith("# Evaluation report") and "NOT RESEARCH RESULTS" in md and "Skipped systems" in md
    assert len(pd.read_csv(out / "per_question.csv")) == 3 * 52 and (out / "answer_quality.png").stat().st_size > 5000


def test_all_four_systems_run_when_llm_is_available(index, settings, fake_gemini):
    llm = fake_gemini()
    p = build_pipeline(index, settings, llm=llm)
    run = run_evaluation(load_dataset(SAMPLE_DATASET).subset(limit=6), p)
    assert run.modes == ["no_rag", "semantic_rag", "hybrid_rag", "hybrid_verified"] and not run.skipped_systems and run.llm_name == "scripted-gemini"
    assert set(run.summary["system"]) == set(run.modes)
    assert "scripted-gemini" in build_markdown(run)                                  # the report names the LLM that was actually used


def test_one_failing_question_does_not_abort_the_run(index, settings):
    p = build_pipeline(index, settings, use_llm=False)
    real = p.answer

    def flaky(q, mode, *a, **k):
        if "hypervisor" in q.lower():
            raise RuntimeError("boom")
        return real(q, mode, *a, **k)

    p.answer = flaky
    run = run_evaluation(load_dataset(SAMPLE_DATASET).subset(limit=14), p, [Mode.HYBRID_VERIFIED])
    bad = run.per_question[run.per_question["error"] != ""]
    assert len(bad) >= 1 and bad["abstained"].all() and "RuntimeError" in bad.iloc[0]["error"] and run.summary.iloc[0]["n_errors"] == len(bad)


def test_run_classification_never_calls_synthetic_results_research():
    assert classify_run("synthetic_sample", False, "gemini")[0] == "synthetic_smoke_test"
    assert classify_run("real_annotated", True, "gemini")[0] == "synthetic_smoke_test"
    t, banner, limits = classify_run("real_annotated", False, None)
    assert t == "user_dataset" and any("No Gemini key" in x for x in limits) and "NOT RESEARCH" not in banner


def test_threshold_calibration_returns_split_and_holdout_metrics(index, settings):
    out = calibrate(load_dataset(SAMPLE_DATASET), build_pipeline(index, settings, use_llm=False), holdout=0.3, seed=0)
    assert out["n_dev"] + out["n_holdout"] == 52 and 0 <= out["best_on_dev"]["f1"] <= 1 and {"precision", "recall", "f1"} <= set(out["holdout"])
    assert out["holdout"]["tp"] + out["holdout"]["fn"] == round(13 * 0.3)             # held-out split is stratified by answerability

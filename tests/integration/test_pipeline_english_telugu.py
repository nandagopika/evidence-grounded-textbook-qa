import pytest

from textbookqa.models import Mode
from textbookqa.pipelines.qa_pipeline import ABSTAIN_EN, ABSTAIN_TE, UNSUPPORTED_LANG_EN, PipelineUnavailableError
from textbookqa.retrieval.retriever import Retriever


# ------------------------------------------------------------------ English
@pytest.mark.parametrize("question,expected_page,must_contain", [
    ("What is a hypervisor?", 8, "software layer"),
    ("How much downtime per year does 99.99 percent availability allow?", 16, "52.6 minutes"),
    ("What are the six Rs of cloud migration?", 19, "six strategies"),   # offline extractive mode returns the intro sentence, not the list (needs Gemini)
    ("What are spot instances?", 17, "spare provider capacity"),
    ("What is a cold start in serverless computing?", 18, "extra delay"),
    ("What is the principle of least privilege?", 14, "minimum permissions"),
])
@pytest.mark.parametrize("mode", [Mode.SEMANTIC_RAG, Mode.HYBRID_RAG, Mode.HYBRID_VERIFIED])
def test_english_questions_are_answered_with_correct_page_citations(pipeline, mode, question, expected_page, must_contain):
    r = pipeline.answer(question, mode)
    assert not r.abstained and r.language == "en"
    assert must_contain.lower() in r.answer_text_en.lower()
    assert expected_page in {c["pdf_page"] for c in r.citations}
    assert f"PDF p. {expected_page}" in r.answer_text_en                      # inline marker shows printed + PDF page
    assert r.citation_report.invalid_ids == [] and r.timings_ms["total_ms"] > 0 and r.embedder_name.startswith("offline")


def test_verified_mode_attaches_claim_verdicts_other_modes_do_not(pipeline):
    verified = pipeline.answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    plain = pipeline.answer("What is a hypervisor?", Mode.HYBRID_RAG)
    assert verified.claims and all(c.verdict.value == "Supported" for c in verified.claims) and verified.sufficiency.sufficient
    assert not plain.claims and plain.sufficiency is None


def test_multi_page_question_cites_both_pages(pipeline):
    r = pipeline.answer("What is the difference between IaaS, PaaS and SaaS?", Mode.HYBRID_VERIFIED)
    assert {5, 6} & {c["pdf_page"] for c in r.citations} and not r.abstained


def test_hybrid_retrieval_finds_gold_page_for_every_answerable_sample_question(index, settings):
    """Regression guard for the offline stand-in embedder (NOT a research result)."""
    from conftest import SAMPLE_DATASET
    from textbookqa.evaluation.dataset import load_dataset
    from textbookqa.retrieval.query_processor import QueryProcessor
    retriever, qp = Retriever(index, settings), QueryProcessor()
    ds = load_dataset(SAMPLE_DATASET)
    misses = [q.id for q in ds.questions if q.answerable and not ({p for rc in retriever.retrieve(qp.process(q.question), "hybrid", 3) for p in rc.chunk.pages} & set(q.gold_pages))]
    assert len(misses) <= 2, misses


def test_modes_and_inputs_edge_cases(pipeline):
    assert Mode.NO_RAG not in pipeline.available_modes
    with pytest.raises(PipelineUnavailableError):
        pipeline.answer("What is a hypervisor?", Mode.NO_RAG)
    empty = pipeline.answer("   ", Mode.HYBRID_VERIFIED)
    assert empty.abstained and "Empty" in empty.abstain_reason
    hindi = pipeline.answer("क्लाउड कंप्यूटिंग क्या है?", Mode.HYBRID_VERIFIED)
    assert hindi.abstained and hindi.answer_text == UNSUPPORTED_LANG_EN
    assert pipeline.answer("What is a hypervisor?", "hybrid_verified").mode is Mode.HYBRID_VERIFIED   # accepts strings
    assert len(pipeline.answer("What is a hypervisor?", Mode.SEMANTIC_RAG, top_k=2).retrieved) == 2


# ------------------------------------------------------------------ Telugu
@pytest.mark.parametrize("question,gold", [
    ("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?", {3}),
    ("క్లౌడ్ కంప్యూటింగ్ యొక్క ఐదు ముఖ్యమైన లక్షణాలు ఏవి?", {4}),
    ("హైపర్‌వైజర్ అంటే ఏమిటి?", {8}),
    ("లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?", {12}),
    ("ప్రైవేట్ క్లౌడ్ మరియు పబ్లిక్ క్లౌడ్ మధ్య తేడా ఏమిటి?", {7}),
    ("సర్వర్‌లెస్ కంప్యూటింగ్ అంటే ఏమిటి?", {18}),
])
def test_telugu_questions_retrieve_and_cite_the_right_page_offline(pipeline, question, gold):
    r = pipeline.answer(question, Mode.HYBRID_VERIFIED)
    assert r.language == "te" and not r.abstained
    assert gold & {c["pdf_page"] for c in r.citations}
    assert any("Gemini" in n for n in r.notes) and r.answer_text == r.answer_text_en     # offline: English verified answer + honest note


def test_telugu_routing_dense_uses_original_text_sparse_uses_translation(pipeline, monkeypatch):
    seen = {}
    index = pipeline.index
    real_dense, real_sparse = index.dense_search, index.sparse_search
    monkeypatch.setattr(index, "dense_search", lambda text, k: (seen.setdefault("dense", text), real_dense(text, k))[1])
    monkeypatch.setattr(index, "sparse_search", lambda terms, k: (seen.setdefault("sparse", list(terms)), real_sparse(terms, k))[1])
    q = "లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?"
    r = pipeline.answer(q, Mode.HYBRID_RAG)
    assert seen["dense"] == q                                                   # multilingual dense retrieval on the ORIGINAL Telugu
    assert "balanc" in seen["sparse"] and "load" in seen["sparse"]              # BM25 on the English translation
    assert r.processed_query.translation_method == "glossary" and r.processed_query.translation_degraded


def test_telugu_out_of_domain_question_abstains_with_telugu_message(pipeline):
    r = pipeline.answer("క్వాంటం కంప్యూటింగ్‌లో క్యూబిట్ అంటే ఏమిటి?", Mode.HYBRID_VERIFIED)
    assert r.abstained and r.answer_text == ABSTAIN_TE and r.answer_text_en == ABSTAIN_EN and "quantum" in r.abstain_reason


def test_mixed_script_question_is_treated_as_telugu(pipeline):
    r = pipeline.answer("IaaS, PaaS మరియు SaaS మధ్య తేడా ఏమిటి?", Mode.HYBRID_VERIFIED)
    assert r.language == "te" and not r.abstained and {5, 6} & {c["pdf_page"] for c in r.citations}


# ------------------------------------------------------------------ unanswerable / refusal
@pytest.mark.parametrize("question", [
    "What is quantum computing and how do qubits work?",
    "Explain how blockchain consensus algorithms such as proof of work operate.",
    "Who won the 2018 FIFA World Cup?",
    "How do I configure a Kubernetes ingress controller with NGINX?",
    "What is the monthly price of an AWS EC2 t3.micro instance in the Mumbai region?",
    "Which hypervisor does Amazon use on Graviton processors?",
    "Describe the history of cloud computing adoption in Japan.",
    "బ్లాక్‌చైన్ ఎలా పనిచేస్తుంది?",
])
def test_unanswerable_questions_are_refused_with_a_reason(pipeline, question):
    r = pipeline.answer(question, Mode.HYBRID_VERIFIED)
    assert r.abstained and r.abstain_reason and not r.citations and r.sufficiency
    assert "coverage" in r.sufficiency.signals                       # the decision trail is always exposed
    assert not r.sufficiency.sufficient or "key terms" in r.abstain_reason   # refused by the sufficiency check, or by the generator's own coverage guard


@pytest.mark.xfail(strict=False, reason="KNOWN LIMITATION: every word of this question occurs in the book, so lexical signals cannot tell it is unanswerable. "
                                        "The optional Gemini sufficiency judge is designed to catch such cases (see test_gemini_flow).")
@pytest.mark.parametrize("question", ["What is the current share price of Amazon?", "అమెజాన్ షేర్ ధర ఎంత?"])
def test_same_vocabulary_unanswerable_questions_known_limitation(pipeline, question):
    assert pipeline.answer(question, Mode.HYBRID_VERIFIED).abstained


def test_answerable_questions_are_not_falsely_refused(pipeline):
    from conftest import SAMPLE_DATASET
    from textbookqa.evaluation.dataset import load_dataset
    ds = load_dataset(SAMPLE_DATASET)
    refused = [q.id for q in ds.questions if q.answerable and pipeline.answer(q.question, Mode.HYBRID_VERIFIED).abstained]
    assert refused == []

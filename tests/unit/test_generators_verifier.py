import json

import pytest

from textbookqa.generation.generators import ExtractiveAnswerGenerator, GeminiAnswerGenerator, GeminiNoRagGenerator
from textbookqa.generation.llm import LLMError, ScriptedLLM
from textbookqa.models import ProcessedQuery, Verdict
from textbookqa.retrieval.retriever import Retriever
from textbookqa.verification.citations import citations_from_claims, validate_citations
from textbookqa.verification.sufficiency import EvidenceSufficiencyChecker
from textbookqa.verification.verifier import LLMClaimVerifier, LexicalClaimVerifier, quote_in_text, split_claims, summarize_verdicts


def pq(text, lang="en", english=None, unmatched=()):
    return ProcessedQuery(text, lang, english or text, text, english or text, unmatched_terms=list(unmatched))


@pytest.fixture()
def retrieved(index, settings):
    def go(q, k=5, method="hybrid"):
        r = Retriever(index, settings).retrieve(pq(q), method, k)
        for i, x in enumerate(r, 1):
            x.passage_id = f"P{i}"
        return r
    return go


# ------------------------------------------------------------------ generators
def test_grounded_generator_parses_json_and_drops_invented_passage_ids(retrieved):
    ret = retrieved("What is a hypervisor?")
    payload = {"answerable": True, "sentences": [{"text": "A hypervisor creates VMs. [P1]", "passages": ["P1", "P99"]}, {"text": "  ", "passages": []}], "missing_information": ""}
    out = GeminiAnswerGenerator(ScriptedLLM([json.dumps(payload)])).generate("What is a hypervisor?", ret)
    assert out.answerable and len(out.sentences) == 1
    s = out.sentences[0]
    assert s.text == "A hypervisor creates VMs." and s.passage_ids == ["P1"] and s.raw_passage_ids == ["P1", "P99"]


def test_grounded_generator_refusal_and_fallback_shapes(retrieved):
    ret = retrieved("What is quantum computing?")
    refusal = '{"answerable": false, "sentences": [], "missing_information": "The passages never mention qubits."}'
    out = GeminiAnswerGenerator(ScriptedLLM([refusal])).generate("q", ret)
    assert not out.answerable and "qubits" in out.missing_information
    legacy = GeminiAnswerGenerator(ScriptedLLM(['```json\n{"answer": "First fact here. Second fact here."}\n```'])).generate("q", ret)
    assert legacy.answerable and [s.text for s in legacy.sentences] == ["First fact here.", "Second fact here."]
    empty = GeminiAnswerGenerator(ScriptedLLM(['{"answerable": true, "sentences": []}'])).generate("q", ret)
    assert not empty.answerable


def test_no_rag_generator_splits_sentences():
    out = GeminiNoRagGenerator(ScriptedLLM(["Cloud is elastic. It is pay per use."])).generate("What is cloud?", [])
    assert [s.text for s in out.sentences] == ["Cloud is elastic.", "It is pay per use."] and not any(s.passage_ids for s in out.sentences)


def test_extractive_generator_selects_relevant_sentences_with_exact_pages(retrieved, index):
    ret = retrieved("How much downtime per year does 99.99 percent availability allow?")
    out = ExtractiveAnswerGenerator(index.idf).generate("How much downtime per year does 99.99 percent availability allow?", ret)
    assert out.answerable and any("52.6 minutes" in s.text for s in out.sentences)
    assert all(s.pages == [16] for s in out.sentences if "52.6" in s.text)


def test_extractive_generator_declines_unrelated_question(retrieved, index):
    out = ExtractiveAnswerGenerator(index.idf).generate("Who won the FIFA World Cup?", retrieved("Who won the FIFA World Cup?"))
    assert not out.answerable
    assert not ExtractiveAnswerGenerator(index.idf).generate("the of and", []).answerable


# ------------------------------------------------------------------ lexical verifier
def test_lexical_verifier_three_verdicts_with_numbers_and_negation(retrieved, index):
    ret = retrieved("downtime availability 99.99 percent")
    v = LexicalClaimVerifier(index.idf)
    res = v.verify([
        "An availability of 99.99 percent allows about 52.6 minutes of downtime per year.",
        "An availability of 99.99 percent allows about 8 hours of downtime per year.",        # wrong number
        "An availability of 99.99 percent does not allow any downtime per year.",             # negation mismatch
        "Quantum computers use qubits to factor large integers.",
    ], ret)
    assert [r.verdict for r in res] == [Verdict.SUPPORTED, Verdict.PARTIAL, Verdict.PARTIAL, Verdict.UNSUPPORTED]
    assert res[0].evidence_page == 16 and res[0].evidence_page_label == "p. 14 (PDF p. 16)" and res[0].evidence_chunk_id
    assert "number" in res[1].reason and "Negation" in res[2].reason and res[3].evidence_page is None


def test_verifier_reports_whether_the_cited_passage_supports_the_claim(retrieved, index):
    ret = retrieved("downtime availability 99.99 percent")
    claim = "An availability of 99.99 percent allows about 52.6 minutes per year."
    right = {rc.chunk_id for rc in ret if 16 in rc.chunk.pages}
    wrong = {rc.chunk_id for rc in ret if 16 not in rc.chunk.pages}
    res = LexicalClaimVerifier(index.idf).verify([claim, claim], ret, [right, wrong])
    assert res[0].cited_ok is True and res[1].cited_ok is False
    assert LexicalClaimVerifier(index.idf).verify([claim], ret)[0].cited_ok is None


def test_claim_without_content_terms_is_unsupported(retrieved, index):
    r = LexicalClaimVerifier(index.idf).verify(["It is what it is."], retrieved("cloud"))[0]
    assert r.verdict is Verdict.UNSUPPORTED


def test_split_claims_and_summary(retrieved, index):
    assert split_claims(["Cloud scales well. [P1]", "No.", "  "]) == ["Cloud scales well."]
    res = LexicalClaimVerifier(index.idf).verify(["Spot instances use spare provider capacity at deep discounts.", "Qubits entangle photons."], retrieved("spot instances"))
    s = summarize_verdicts(res)
    assert s["n_claims"] == 2 and s["Supported"] == 1 and s["Unsupported"] == 1 and s["unsupported_rate"] == 0.5


# ------------------------------------------------------------------ LLM verifier (scripted)
def llm_verdicts(*items):
    return ScriptedLLM([json.dumps({"verdicts": list(items)})])


def test_llm_verifier_accepts_verbatim_quote_and_downgrades_fabricated_one(retrieved, index):
    ret = retrieved("spot instances")
    pid = next(r.passage_id for r in ret if 17 in r.chunk.pages)
    lex = LexicalClaimVerifier(index.idf)
    claims = ["Spot instances use spare provider capacity at deep discounts.", "Spot instances are free of charge forever."]
    llm = llm_verdicts(
        {"claim": 1, "verdict": "supported", "passage": pid, "quote": "use spare provider capacity at deep discounts", "reason": "stated"},
        {"claim": 2, "verdict": "supported", "passage": pid, "quote": "Spot instances never cost anything at all", "reason": "made up"},
    )
    res = LLMClaimVerifier(llm, lex).verify(claims, ret)
    assert res[0].verdict is Verdict.SUPPORTED and res[0].evidence_page == 17 and res[0].method == "llm+validation"
    assert res[1].verdict is not Verdict.SUPPORTED and "quote could not be found" in res[1].reason   # LLM agreement is not trusted blindly


def test_llm_verifier_falls_back_to_lexical_on_failure_or_missing_claims(retrieved, index):
    ret = retrieved("spot instances")
    lex = LexicalClaimVerifier(index.idf)
    claims = ["Spot instances use spare provider capacity at deep discounts.", "Qubits entangle photons."]
    failed = LLMClaimVerifier(ScriptedLLM(lambda p, m: LLMError("down")), lex).verify(claims, ret)
    assert [r.method for r in failed] == ["lexical-fallback"] * 2 and failed[0].verdict is Verdict.SUPPORTED
    partial = LLMClaimVerifier(llm_verdicts({"claim": 1, "verdict": "unsupported", "reason": "no"}), lex).verify(claims, ret)
    assert partial[0].verdict is Verdict.UNSUPPORTED and partial[1].method == "lexical-fallback"


def test_quote_matching():
    text = "The Provider can reclaim them at short   notice."
    assert quote_in_text("provider can reclaim them at short notice", text)
    assert not quote_in_text("completely different words about storage", text) and not quote_in_text("", text)


# ------------------------------------------------------------------ sufficiency
def test_sufficiency_lexical_signals(retrieved, index):
    chk = EvidenceSufficiencyChecker(index.idf, 0.5)
    ok = chk.check(pq("What is a hypervisor?"), retrieved("What is a hypervisor?"))
    assert ok.sufficient and ok.signals["coverage"] >= 0.5
    bad = chk.check(pq("What is quantum computing and how do qubits work?"), retrieved("What is quantum computing and how do qubits work?"))
    assert not bad.sufficient and "quantum" in bad.reason and "qubit" in bad.signals["missing_terms"]
    assert not chk.check(pq("x"), []).sufficient


def test_sufficiency_dense_floor_and_untranslated_telugu_terms(retrieved, index):
    r = retrieved("What is a hypervisor?")
    top = max(x.dense_score or 0 for x in r)
    assert not EvidenceSufficiencyChecker(index.idf, 0.0, min_dense_similarity=top + 0.5).check(pq("What is a hypervisor?"), r).sufficient
    te = pq("హైపర్వైజర్ జెల్లీ", "te", "hypervisor", unmatched=["జెల్లీ"])
    cov_unknown, missing = EvidenceSufficiencyChecker(index.idf).coverage(te, r)
    cov_plain, _ = EvidenceSufficiencyChecker(index.idf).coverage(pq("hypervisor"), r)
    assert cov_unknown < cov_plain and "జెల్లీ" in missing


def test_sufficiency_llm_judge_can_veto_and_errors_are_tolerated(retrieved, index):
    q, r = pq("What is a hypervisor?"), retrieved("What is a hypervisor?")
    veto = EvidenceSufficiencyChecker(index.idf, 0.5, llm=ScriptedLLM(['{"answerable": false, "reason": "only mentions it in passing"}'])).check(q, r)
    assert not veto.sufficient and "passing" in veto.reason
    yes = EvidenceSufficiencyChecker(index.idf, 0.5, llm=ScriptedLLM(['{"answerable": true, "reason": "ok"}'])).check(q, r)
    assert yes.sufficient and yes.signals["llm_judge"]["answerable"]
    err = EvidenceSufficiencyChecker(index.idf, 0.5, llm=ScriptedLLM(lambda p, m: LLMError("down"))).check(q, r)
    assert err.sufficient and "llm_judge_error" in err.signals


# ------------------------------------------------------------------ citations
def test_citation_validation_and_page_citations(retrieved, index):
    from textbookqa.models import AnswerSentence

    ret = retrieved("What is a hypervisor?")
    sents = [AnswerSentence("A", ["P1"], raw_passage_ids=["P1", "P42"]), AnswerSentence("B", [], raw_passage_ids=[]), AnswerSentence("C", ["P2"])]
    rep = validate_citations(sents, ret)
    assert rep.valid_ids == ["P1", "P2"] and rep.invalid_ids == ["P42"] and rep.uncited_sentences == [1] and rep.validity == pytest.approx(2 / 3)
    claims = LexicalClaimVerifier(index.idf).verify(["A hypervisor is the software layer that creates and runs virtual machines."] * 2, ret)
    cites = citations_from_claims(claims, ret)
    assert len(cites) == 1 and cites[0]["pdf_page"] == 8 and cites[0]["claim_indices"] == [0, 1] and "p. 6" in cites[0]["label"]

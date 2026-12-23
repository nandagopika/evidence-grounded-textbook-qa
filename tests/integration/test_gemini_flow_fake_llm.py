"""Full pipeline in Gemini mode, with a scripted LLM instead of the network."""
import json

from textbookqa.generation.llm import LLMError, ScriptedLLM
from textbookqa.models import Mode, Verdict
from textbookqa.pipelines.factory import build_pipeline

HALLUCINATION = {"answerable": True, "sentences": [
    {"text": "A hypervisor is the software layer that creates and runs virtual machines.", "passages": ["P1"]},
    {"text": "Hypervisors were invented by Google in 1999 to schedule web crawlers.", "passages": ["P1", "P77"]}]}
VERDICTS = [
    {"claim": 1, "verdict": "supported", "passage": "P1", "quote": "is the software layer that creates and runs virtual machines", "reason": "stated"},
    {"claim": 2, "verdict": "unsupported", "reason": "No passage says this."}]


def pipe(index, settings, llm):
    return build_pipeline(index, settings, llm=llm)


def test_verification_removes_hallucinated_claim_and_flags_invented_citation(index, settings, fake_gemini):
    llm = fake_gemini(grounded=HALLUCINATION, verdicts=VERDICTS)
    r = pipe(index, settings, llm).answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    assert not r.abstained and "Google" not in r.answer_text and "1999" not in r.answer_text
    assert [c.verdict for c in r.claims] == [Verdict.SUPPORTED, Verdict.UNSUPPORTED]
    assert any("unsupported claim" in n for n in r.notes) and any("P77" in n for n in r.notes)
    assert r.citation_report.invalid_ids == ["P77"] and {c["pdf_page"] for c in r.citations} == {8}
    assert r.generator_name.startswith("grounded:scripted-gemini") and "llm+validation" in {c.method for c in r.claims}


def test_without_verification_the_hallucination_reaches_the_user(index, settings, fake_gemini):
    r = pipe(index, settings, fake_gemini(grounded=HALLUCINATION)).answer("What is a hypervisor?", Mode.HYBRID_RAG)
    assert "Google" in r.answer_text and not r.claims          # the baseline has no defence: this is what verification fixes


def test_verifier_cannot_be_fooled_by_fabricated_quote(index, settings, fake_gemini):
    liar = [{"claim": 1, "verdict": "supported", "passage": "P1", "quote": "is the software layer that creates and runs virtual machines", "reason": "ok"},
            {"claim": 2, "verdict": "supported", "passage": "P1", "quote": "Google invented hypervisors in 1999", "reason": "trust me"}]
    r = pipe(index, settings, fake_gemini(grounded=HALLUCINATION, verdicts=liar)).answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    bad = next(c for c in r.claims if "Google" in c.claim)
    assert bad.verdict is not Verdict.SUPPORTED and "quote could not be found" in bad.reason
    assert "1999" not in r.answer_text or "(partially supported)" in r.answer_text


def test_all_claims_unsupported_leads_to_abstention_with_verdicts_kept(index, settings, fake_gemini):
    all_bad = {"answerable": True, "sentences": [{"text": "Hypervisors were invented by Google in 1999.", "passages": ["P1"]}]}
    r = pipe(index, settings, fake_gemini(grounded=all_bad, verdicts=[{"claim": 1, "verdict": "unsupported", "reason": "no"}])).answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    assert r.abstained and "could be verified" in r.abstain_reason and r.claims and r.claims[0].verdict is Verdict.UNSUPPORTED


def test_llm_sufficiency_judge_vetoes_before_any_generation(index, settings, fake_gemini):
    llm = fake_gemini(sufficiency={"answerable": False, "reason": "The passages never give a share price."})
    r = pipe(index, settings, llm).answer("What is the current share price of Amazon?", Mode.HYBRID_VERIFIED)
    assert r.abstained and "share price" in r.abstain_reason
    assert not any((c["system"] or "").startswith("You are a careful teaching assistant") for c in llm.calls)   # never reached generation


def test_generator_refusal_becomes_abstention(index, settings, fake_gemini):
    llm = fake_gemini(grounded={"answerable": False, "sentences": [], "missing_information": "Passages do not define it."})
    r = pipe(index, settings, llm).answer("What is a hypervisor?", Mode.HYBRID_RAG)
    assert r.abstained and r.abstain_reason == "Passages do not define it."


def test_gemini_failure_degrades_to_extractive_answer_with_note(index, settings, fake_gemini):
    r = pipe(index, settings, fake_gemini(fail=("grounded",))).answer("What is a hypervisor?", Mode.HYBRID_RAG)
    assert not r.abstained and r.generator_name == "extractive-offline" and any("Gemini generation failed" in n for n in r.notes)


def test_verifier_failure_degrades_to_lexical_verification(index, settings, fake_gemini):
    r = pipe(index, settings, fake_gemini(fail=("verify",))).answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    assert not r.abstained and {c.method for c in r.claims} == {"lexical-fallback"}


def test_telugu_question_with_gemini_verify_then_translate(index, settings, fake_gemini):
    llm = fake_gemini()
    r = pipe(index, settings, llm).answer("హైపర్‌వైజర్ అంటే ఏమిటి?", Mode.HYBRID_VERIFIED)
    assert not r.abstained and r.language == "te"
    assert "హైపర్‌వైజర్" in r.answer_text and "software layer" in r.answer_text_en     # Telugu shown, English verified version kept
    assert r.processed_query.translation_method == "gemini" and not r.processed_query.translation_degraded
    assert r.processed_query.dense_text == "హైపర్‌వైజర్ అంటే ఏమిటి?" and "hypervisor" in r.processed_query.english_text.lower()
    assert any("translation of the verified English answer" in n for n in r.notes)
    skipped = pipe(index, settings, fake_gemini()).answer("హైపర్‌వైజర్ అంటే ఏమిటి?", Mode.HYBRID_VERIFIED, translate_answer=False)
    assert skipped.answer_text == skipped.answer_text_en


def test_no_rag_baseline_uses_llm_only_and_has_no_citations(index, settings, fake_gemini):
    llm = fake_gemini(no_rag="A hypervisor manages virtual machines. It sits between hardware and guests.")
    r = pipe(index, settings, llm).answer("What is a hypervisor?", Mode.NO_RAG)
    assert Mode.NO_RAG in pipe(index, settings, llm).available_modes
    assert r.answer_text.startswith("A hypervisor manages") and not r.retrieved and not r.citations and any("No retrieval" in n for n in r.notes)


def test_all_four_modes_available_with_llm(index, settings, fake_gemini):
    assert [m.value for m in pipe(index, settings, fake_gemini()).available_modes] == ["no_rag", "semantic_rag", "hybrid_rag", "hybrid_verified"]


def test_prompts_contain_grounding_rules_and_passages(index, settings, fake_gemini):
    llm = fake_gemini()
    pipe(index, settings, llm).answer("What is a hypervisor?", Mode.HYBRID_RAG)
    g = next(c for c in llm.calls if (c["system"] or "").startswith("You are a careful teaching assistant"))
    assert "ONLY the numbered passages" in g["system"] and "[P1]" in g["prompt"] and "Question: What is a hypervisor?" in g["prompt"] and g["json_mode"]

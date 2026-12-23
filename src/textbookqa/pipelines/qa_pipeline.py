"""The four QA systems behind one interface.

    Mode.NO_RAG           Gemini answers from its own knowledge (baseline 1)
    Mode.SEMANTIC_RAG     dense FAISS retrieval -> grounded generation (baseline 2)
    Mode.HYBRID_RAG       BM25 + FAISS fused with RRF -> grounded generation (baseline 3)
    Mode.HYBRID_VERIFIED  hybrid retrieval -> evidence-sufficiency check -> grounded generation
                          -> claim-level verification -> unsupported claims removed / abstention
                          (the proposed system)

Telugu questions: retrieval is multilingual (see ``QueryProcessor``); the answer is generated and
VERIFIED in English, then translated to Telugu ("verify-then-translate") when Gemini is available.
"""
from __future__ import annotations

import time

from ..cache import JsonDiskCache
from ..config import Settings
from ..generation.generators import ExtractiveAnswerGenerator, GeminiAnswerGenerator, GeminiNoRagGenerator
from ..generation.llm import LLMClient, LLMError
from ..indexing.index_manager import DocumentIndex
from ..language.translate import Translator
from ..logging_utils import get_logger
from ..models import AnswerSentence, GeneratedAnswer, Mode, ProcessedQuery, QAResult, RetrievedChunk, Verdict
from ..retrieval.query_processor import QueryProcessor
from ..retrieval.retriever import Retriever
from ..verification.citations import citations_from_claims, citations_from_sentences, inline_marker, validate_citations
from ..verification.sufficiency import EvidenceSufficiencyChecker
from ..verification.verifier import LLMClaimVerifier, LexicalClaimVerifier, split_claims

log = get_logger("pipeline")

ABSTAIN_EN = "I couldn't find enough evidence in the selected textbook to answer this question reliably."
ABSTAIN_TE = "ఎంచుకున్న పాఠ్యపుస్తకంలో ఈ ప్రశ్నకు విశ్వసనీయంగా సమాధానం ఇవ్వడానికి తగిన ఆధారాలు దొరకలేదు."
UNSUPPORTED_LANG_EN = "This system supports English and Telugu questions only."


class PipelineUnavailableError(RuntimeError):
    """A requested mode needs a component that is not configured (e.g. Gemini for the no-RAG baseline)."""


class QAPipeline:
    def __init__(
        self,
        index: DocumentIndex,
        settings: Settings,
        llm: LLMClient | None = None,
        cache: JsonDiskCache | None = None,
    ):
        self.index = index
        self.settings = settings
        self.llm = llm
        self.translator = Translator(llm, cache)
        self.query_processor = QueryProcessor(self.translator)
        self.retriever = Retriever(index, settings)
        self.extractive = ExtractiveAnswerGenerator(index.idf)
        self.grounded = GeminiAnswerGenerator(llm) if llm is not None else self.extractive
        self.no_rag = GeminiNoRagGenerator(llm) if llm is not None else None
        self.lexical_verifier = LexicalClaimVerifier(index.idf, settings.supported_threshold, settings.partial_threshold)
        self.verifier = LLMClaimVerifier(llm, self.lexical_verifier) if (llm is not None and settings.use_llm_verifier) else self.lexical_verifier
        min_dense = settings.min_dense_similarity if settings.min_dense_similarity is not None else getattr(index.embedder, "default_min_similarity", 0.0)
        self.sufficiency = EvidenceSufficiencyChecker(
            index.idf, settings.min_query_coverage, min_dense, llm if settings.use_llm_sufficiency else None
        )

    @property
    def available_modes(self) -> list[Mode]:
        modes = [Mode.SEMANTIC_RAG, Mode.HYBRID_RAG, Mode.HYBRID_VERIFIED]
        return ([Mode.NO_RAG] if self.no_rag is not None else []) + modes

    # ------------------------------------------------------------------ helpers
    def _abstain(self, question, mode, pq, reason, t0, timings, retrieved=None, sufficiency=None, notes=None) -> QAResult:
        lang = pq.language if pq else "en"
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return QAResult(
            question=question, mode=mode, language=lang,
            answer_text=ABSTAIN_TE if lang == "te" else ABSTAIN_EN, answer_text_en=ABSTAIN_EN,
            abstained=True, abstain_reason=reason, retrieved=retrieved or [], sufficiency=sufficiency,
            processed_query=pq, timings_ms=timings, notes=notes or [], generator_name=self.grounded.name,
            embedder_name=self.index.embedder.name,
        )

    @staticmethod
    def _timed(timings: dict, key: str, started: float) -> None:
        timings[key] = (time.perf_counter() - started) * 1000

    # ------------------------------------------------------------------ main entry
    def answer(self, question: str, mode: Mode | str = Mode.HYBRID_VERIFIED, top_k: int | None = None, translate_answer: bool = True) -> QAResult:
        mode = Mode(mode)
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        notes: list[str] = []
        top_k = top_k or self.settings.top_k

        if not (question or "").strip():
            pq = ProcessedQuery("", "unknown", "", "", "")
            return self._abstain(question, mode, pq, "Empty question.", t0, timings)
        if mode is Mode.NO_RAG and self.no_rag is None:
            raise PipelineUnavailableError("The 'Gemini without RAG' baseline requires a Gemini API key.")

        s = time.perf_counter()
        pq = self.query_processor.process(question)
        self._timed(timings, "query_processing_ms", s)
        if pq.language not in ("en", "te"):
            res = self._abstain(question, mode, pq, UNSUPPORTED_LANG_EN, t0, timings)
            res.answer_text = res.answer_text_en = UNSUPPORTED_LANG_EN
            return res
        if pq.translation_degraded:
            notes.append("Telugu query translated with the small offline glossary (no Gemini): keyword retrieval may miss unknown terms; dense multilingual retrieval still uses your original Telugu.")
        q_en = pq.english_text if pq.language == "te" else question

        # ---------- baseline 1: no retrieval
        if mode is Mode.NO_RAG:
            s = time.perf_counter()
            try:
                ga = self.no_rag.generate(q_en, [], question)
            except LLMError as exc:
                return self._abstain(question, mode, pq, f"LLM unavailable: {exc}", t0, timings, notes=notes)
            self._timed(timings, "generation_ms", s)
            text = " ".join(x.text for x in ga.sentences)
            timings["total_ms"] = (time.perf_counter() - t0) * 1000
            notes.append("No retrieval: this answer comes from the model's own memory and carries no citations.")
            return QAResult(question, mode, pq.language, text, text, sentences=ga.sentences, processed_query=pq,
                            timings_ms=timings, notes=notes, generator_name=ga.generator, embedder_name=self.index.embedder.name,
                            abstained=not ga.answerable)

        # ---------- retrieval
        s = time.perf_counter()
        retrieved = self.retriever.retrieve(pq, "dense" if mode is Mode.SEMANTIC_RAG else "hybrid", top_k)
        self._timed(timings, "retrieval_ms", s)
        from ..generation.prompts import assign_passage_ids
        assign_passage_ids(retrieved)

        # ---------- evidence sufficiency (proposed system only)
        suff = None
        if mode is Mode.HYBRID_VERIFIED:
            s = time.perf_counter()
            suff = self.sufficiency.check(pq, retrieved)
            self._timed(timings, "sufficiency_ms", s)
            if not suff.sufficient:
                return self._abstain(question, mode, pq, suff.reason, t0, timings, retrieved, suff, notes)

        # ---------- generation (with graceful degradation)
        s = time.perf_counter()
        generator = self.grounded
        try:
            ga: GeneratedAnswer = generator.generate(q_en, retrieved, question)
        except LLMError as exc:
            log.warning("Grounded generation failed (%s); using extractive fallback.", str(exc)[:150])
            notes.append(f"Gemini generation failed ({str(exc)[:100]}); showing extractive answer from the retrieved text instead.")
            generator = self.extractive
            ga = generator.generate(q_en, retrieved, question)
        self._timed(timings, "generation_ms", s)
        if not ga.answerable:
            reason = ga.missing_information or "The model judged that the retrieved passages do not contain the answer."
            return self._abstain(question, mode, pq, reason, t0, timings, retrieved, suff, notes)

        sentences = ga.sentences
        claims = []
        citations: list[dict]
        # ---------- claim-level verification (proposed system only)
        if mode is Mode.HYBRID_VERIFIED:
            s = time.perf_counter()
            by_pid = {rc.passage_id: rc.chunk_id for rc in retrieved}
            texts = [x.text for x in sentences]
            kept_idx = [i for i, t in enumerate(texts) if len(t.split()) >= 3]
            cited = [{by_pid[p] for p in sentences[i].passage_ids if p in by_pid} for i in kept_idx]
            claims = self.verifier.verify([texts[i] for i in kept_idx], retrieved, cited)
            self._timed(timings, "verification_ms", s)
            n = len(claims)
            n_sup = sum(c.verdict is Verdict.SUPPORTED for c in claims)
            n_part = sum(c.verdict is Verdict.PARTIAL for c in claims)
            if n == 0 or n_sup == 0 or (n_sup + n_part) / n < self.settings.min_supported_ratio:
                reason = f"Only {n_sup} of {n} generated claims could be verified against the textbook, so the answer was withheld."
                res = self._abstain(question, mode, pq, reason, t0, timings, retrieved, suff, notes)
                return self._with_claims(res, claims)
            keep = [(sentences[kept_idx[c.claim_index]], c) for c in claims if c.verdict is not Verdict.UNSUPPORTED]
            dropped = n - len(keep)
            if dropped:
                notes.append(f"{dropped} unsupported claim(s) were removed from the answer.")
            parts = []
            for sent, c in keep:
                marker = inline_marker([c.evidence_page_label or ""] if c.evidence_page_label else [])
                flag = " (partially supported)" if c.verdict is Verdict.PARTIAL else ""
                parts.append(f"{sent.text}{marker}{flag}")
            answer_en = " ".join(parts)
            final_sentences = [x for x, _ in keep]
            citations = citations_from_claims(claims, retrieved)
        else:
            by_pid = {rc.passage_id: rc for rc in retrieved}
            parts = []
            for sent in sentences:
                labels = []
                for pid in sent.passage_ids:
                    rc = by_pid.get(pid)
                    if rc:
                        labels += [rc.chunk.page_label(p) for p in (sent.pages or rc.chunk.pages)]
                parts.append(sent.text + inline_marker(labels))
            answer_en = " ".join(parts)
            final_sentences = sentences
            citations = citations_from_sentences(sentences, retrieved)

        report = validate_citations(sentences, retrieved)
        if report.invalid_ids:
            notes.append(f"The model cited passage ids that were not retrieved ({', '.join(sorted(set(report.invalid_ids)))}); they were ignored.")

        # ---------- verify-then-translate for Telugu
        answer_text = answer_en
        if pq.language == "te" and translate_answer:
            s = time.perf_counter()
            tr = self.translator.to_telugu(answer_en)
            self._timed(timings, "translation_ms", s)
            if tr.method == "gemini":
                answer_text = tr.text
                notes.append("The Telugu answer is a translation of the verified English answer (the translation itself is not verified).")
            else:
                notes.append("Telugu answer generation needs a Gemini API key; the verified English answer is shown.")
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return QAResult(
            question=question, mode=mode, language=pq.language, answer_text=answer_text, answer_text_en=answer_en,
            sentences=final_sentences, retrieved=retrieved, claims=claims, citations=citations, citation_report=report,
            sufficiency=suff, processed_query=pq, timings_ms=timings, notes=notes,
            generator_name=generator.name, embedder_name=self.index.embedder.name,
        )

    @staticmethod
    def _with_claims(result: QAResult, claims) -> QAResult:
        result.claims = claims
        result.notes.append("Claim verdicts are shown for transparency.")
        return result

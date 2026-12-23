"""Answer generators.

* :class:`GeminiAnswerGenerator`  - grounded generation from retrieved passages (JSON with citations).
* :class:`GeminiNoRagGenerator`   - baseline 1: Gemini answering from its own knowledge, no retrieval.
* :class:`ExtractiveAnswerGenerator` - offline fallback needing no LLM: selects the most relevant
  sentences from the retrieved passages (guaranteed grounded; used when no API key is set and in
  tests).
"""
from __future__ import annotations

from typing import Callable, Protocol

from ..logging_utils import get_logger
from ..models import AnswerSentence, GeneratedAnswer, RetrievedChunk
from ..textutils import content_terms, split_sentences, strip_citation_markers
from .llm import LLMClient, LLMError, generate_json
from .prompts import GROUNDED_SYSTEM, NO_RAG_SYSTEM, assign_passage_ids, grounded_prompt, no_rag_prompt

log = get_logger("generation")


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question_en: str, retrieved: list[RetrievedChunk], original_question: str | None = None) -> GeneratedAnswer: ...


class GeminiAnswerGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    @property
    def name(self) -> str:
        return f"grounded:{getattr(self.llm, 'name', 'llm')}"

    def generate(self, question_en, retrieved, original_question=None) -> GeneratedAnswer:
        assign_passage_ids(retrieved)
        valid_ids = {rc.passage_id for rc in retrieved}
        data = generate_json(self.llm, grounded_prompt(question_en, retrieved, original_question), system=GROUNDED_SYSTEM)
        if not isinstance(data, dict):
            raise LLMError("Grounded generation returned JSON that is not an object.")
        answerable = bool(data.get("answerable", True))
        sentences: list[AnswerSentence] = []
        raw_sentences = data.get("sentences")
        if not isinstance(raw_sentences, list) and isinstance(data.get("answer"), str):
            raw_sentences = [{"text": s, "passages": []} for s in split_sentences(data["answer"])]
        for item in raw_sentences or []:
            if isinstance(item, str):
                item = {"text": item, "passages": []}
            text = strip_citation_markers(str(item.get("text", "")).strip())
            if not text:
                continue
            ids = [str(p).strip().strip("[]") for p in (item.get("passages") or item.get("citations") or [])]
            kept = [p for p in ids if p in valid_ids]  # drop invented ids; the validator reports them separately
            sentences.append(AnswerSentence(text=text, passage_ids=kept, raw_passage_ids=ids))
        if answerable and not sentences:
            answerable = False
        return GeneratedAnswer(answerable, sentences, str(data.get("missing_information", "") or ""), raw=str(data)[:2000], generator=self.name)


class GeminiNoRagGenerator:
    """Baseline: no retrieval, no citations."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    @property
    def name(self) -> str:
        return f"no-rag:{getattr(self.llm, 'name', 'llm')}"

    def generate(self, question_en, retrieved, original_question=None) -> GeneratedAnswer:
        text = self.llm.generate(no_rag_prompt(question_en, original_question), system=NO_RAG_SYSTEM, temperature=0.0, max_output_tokens=1024).strip()
        sents = [AnswerSentence(s) for s in split_sentences(text)]
        return GeneratedAnswer(bool(sents), sents, raw=text[:2000], generator=self.name)


class ExtractiveAnswerGenerator:
    """Pick the retrieved sentences that best cover the question's (IDF-weighted) content terms."""

    name = "extractive-offline"

    def __init__(self, idf: Callable[[str], float], max_sentences: int = 3, min_score: float = 0.34):
        self.idf = idf
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, question_en, retrieved, original_question=None) -> GeneratedAnswer:
        assign_passage_ids(retrieved)
        q_terms = list(dict.fromkeys(content_terms(question_en)))
        if not q_terms or not retrieved:
            return GeneratedAnswer(False, [], "Question has no searchable content terms or nothing was retrieved.", generator=self.name)
        total = sum(self.idf(t) for t in q_terms) or 1.0
        cands = []
        for rank, rc in enumerate(retrieved):
            for pos, sent in enumerate(rc.chunk.sentences):
                if sent.is_heading:
                    continue
                words = sent.text.split()
                if len(words) < 6 and not sent.text.rstrip().endswith("."):
                    continue  # skip headings / fragments
                s_terms = set(content_terms(sent.text))
                score = sum(self.idf(t) for t in q_terms if t in s_terms) / total
                if score >= self.min_score:
                    cands.append((-score, rank, pos, rc, sent))
        cands.sort(key=lambda c: (c[0], c[1], c[2]))
        chosen, seen = [], set()
        for neg, rank, pos, rc, sent in cands:
            key = sent.text.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((rank, pos, rc, sent))
            if len(chosen) >= self.max_sentences:
                break
        if not chosen:
            return GeneratedAnswer(False, [], "No retrieved sentence covers enough of the question's key terms.", generator=self.name)
        chosen.sort(key=lambda c: (c[0], c[1]))
        sentences = [AnswerSentence(text=s.text, passage_ids=[rc.passage_id], pages=[s.page]) for _, _, rc, s in chosen]
        return GeneratedAnswer(True, sentences, generator=self.name)

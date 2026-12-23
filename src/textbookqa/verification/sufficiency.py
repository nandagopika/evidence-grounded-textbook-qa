"""Insufficient-evidence detection (the 'refuse instead of hallucinate' mechanism).

Three signals are combined (cheapest first):

1. **Query-term coverage** - the IDF-weighted share of the question's content terms that appear in
   the retrieved passages. A question about "qubits" against a cloud-computing book has rare terms
   that appear nowhere, so coverage is low.
2. **Dense similarity floor** - the top cosine similarity from the vector search must exceed an
   (optional, embedder-specific) floor. Disabled (0.0) until calibrated on real data
   (``scripts/calibrate_thresholds.py``).
3. **LLM sufficiency judge** (optional, only if Gemini is available) - asks whether the passages
   actually *state* the answer; this catches "same topic, answer not in the book" cases that
   lexical signals cannot.

Post-generation checks (generator says not answerable / too few supported claims) live in the
pipeline.
"""
from __future__ import annotations

from typing import Callable

from ..generation.llm import LLMClient, LLMError, generate_json
from ..generation.prompts import SUFFICIENCY_SYSTEM, assign_passage_ids, sufficiency_prompt
from ..logging_utils import get_logger
from ..models import ProcessedQuery, RetrievedChunk, SufficiencyDecision
from ..textutils import TELUGU_RE, content_terms

log = get_logger("sufficiency")


class EvidenceSufficiencyChecker:
    def __init__(
        self,
        idf: Callable[[str], float],
        min_coverage: float = 0.5,
        min_dense_similarity: float = 0.0,
        llm: LLMClient | None = None,
    ):
        self.idf = idf
        self.min_coverage = min_coverage
        self.min_dense_similarity = min_dense_similarity
        self.llm = llm

    def query_terms(self, pq: ProcessedQuery) -> tuple[list[str], list[str]]:
        """(English content terms, untranslated Telugu terms) of the question."""
        terms = list(dict.fromkeys(content_terms(pq.english_text if pq.language == "te" else pq.original)))
        untranslated = [t for t in dict.fromkeys(pq.unmatched_terms) if TELUGU_RE.search(t)] if pq.language == "te" else []
        # drop Telugu tokens that slipped into the English text
        terms = [t for t in terms if not TELUGU_RE.search(t)]
        return terms, untranslated

    def coverage(self, pq: ProcessedQuery, retrieved: list[RetrievedChunk]) -> tuple[float, list[str]]:
        terms, untranslated = self.query_terms(pq)
        pool: set[str] = set()
        for rc in retrieved:
            pool.update(content_terms(rc.chunk.index_text))
        total = sum(self.idf(t) for t in terms)
        covered = sum(self.idf(t) for t in terms if t in pool)
        unseen_weight = 0.5 * self.idf("\u0000unseen\u0000")
        total += unseen_weight * len(untranslated)
        missing = [t for t in terms if t not in pool] + untranslated
        if total <= 0:
            return 0.0, missing
        return covered / total, missing

    def check(self, pq: ProcessedQuery, retrieved: list[RetrievedChunk]) -> SufficiencyDecision:
        signals: dict = {}
        if not retrieved:
            return SufficiencyDecision(False, "Nothing relevant was retrieved from the document.", {"retrieved": 0})
        cov, missing = self.coverage(pq, retrieved)
        signals.update(coverage=round(cov, 3), min_coverage=self.min_coverage, missing_terms=missing[:8])
        dense_scores = [rc.dense_score for rc in retrieved if rc.dense_score is not None]
        top_dense = max(dense_scores) if dense_scores else None
        signals["top_dense_similarity"] = None if top_dense is None else round(top_dense, 3)
        signals["min_dense_similarity"] = self.min_dense_similarity

        if cov < self.min_coverage:
            shown = ", ".join(missing[:5]) or "the key terms"
            return SufficiencyDecision(False, f"The retrieved passages do not mention key terms of the question ({shown}); coverage {cov:.0%} is below the {self.min_coverage:.0%} threshold.", signals)
        if self.min_dense_similarity > 0 and top_dense is not None and top_dense < self.min_dense_similarity:
            return SufficiencyDecision(False, f"Top semantic similarity {top_dense:.2f} is below the {self.min_dense_similarity:.2f} threshold.", signals)

        if self.llm is not None:
            try:
                assign_passage_ids(retrieved)
                q = pq.english_text if pq.language == "te" else pq.original
                data = generate_json(self.llm, sufficiency_prompt(q, retrieved), system=SUFFICIENCY_SYSTEM, max_output_tokens=512)
                answerable = bool(data.get("answerable", True)) if isinstance(data, dict) else True
                signals["llm_judge"] = {"answerable": answerable, "reason": str(data.get("reason", ""))[:200] if isinstance(data, dict) else ""}
                if not answerable:
                    return SufficiencyDecision(False, f"LLM sufficiency check: {signals['llm_judge']['reason'] or 'the passages do not state the answer.'}", signals)
            except LLMError as exc:
                signals["llm_judge_error"] = str(exc)[:120]
                log.warning("LLM sufficiency judge failed; using lexical signals only: %s", str(exc)[:120])
        return SufficiencyDecision(True, "Retrieved evidence covers the question.", signals)

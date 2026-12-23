"""Claim-level verification: Supported / Partially Supported / Unsupported.

Two verifiers share one interface:

* :class:`LexicalClaimVerifier` - offline, deterministic. For each claim it finds the evidence
  window (a sentence or two adjacent sentences from the retrieved passages) with the highest
  IDF-weighted overlap of the claim's content terms, then applies two guards: every number in the
  claim must appear in the evidence, and a negation mismatch prevents "Supported".
  It is conservative about paraphrase (a paraphrased but correct claim may be rated Partially
  Supported) - that is a documented limitation.
* :class:`LLMClaimVerifier` - asks Gemini for an NLI-style verdict per claim with a verbatim
  evidence quote. The quote is then *validated* against the passage text; unverifiable quotes and
  verdicts with no lexical overlap are downgraded, so the verifier cannot simply "agree".
  Falls back to the lexical verifier for any claim the LLM failed to judge.
"""
from __future__ import annotations

import re
from typing import Callable, Protocol, Sequence

from ..generation.llm import LLMClient, LLMError, generate_json
from ..generation.prompts import VERIFY_SYSTEM, assign_passage_ids, verify_prompt
from ..logging_utils import get_logger
from ..models import ClaimVerification, RetrievedChunk, Verdict
from ..textutils import content_terms, extract_numbers, has_negation, normalize_text, strip_citation_markers, tokenize

log = get_logger("verifier")


class ClaimVerifier(Protocol):
    name: str

    def verify(self, claims: Sequence[str], retrieved: list[RetrievedChunk], cited: Sequence[set[str]] | None = None) -> list[ClaimVerification]: ...


def split_claims(sentences: Sequence[str]) -> list[str]:
    """Claims = answer sentences (citation markers removed); fragments of < 3 words are dropped.

    Sentence-level granularity keeps the claim <-> citation mapping simple and auditable. A sentence
    that mixes supported and unsupported details is reported as *Partially Supported*.
    """
    claims: list[str] = []
    for s in sentences:
        s = strip_citation_markers(s).strip()
        if len(s.split()) >= 3:
            claims.append(s)
    return claims


def _label(score: float, supported: float, partial: float) -> Verdict:
    return Verdict.SUPPORTED if score >= supported else Verdict.PARTIAL if score >= partial else Verdict.UNSUPPORTED


class LexicalClaimVerifier:
    name = "lexical"

    def __init__(self, idf: Callable[[str], float], supported_threshold: float = 0.75, partial_threshold: float = 0.40):
        self.idf = idf
        self.supported = supported_threshold
        self.partial = partial_threshold

    def _windows(self, rc: RetrievedChunk):
        sents = [x for x in rc.chunk.sentences if not x.is_heading]
        for i, s in enumerate(sents):
            yield s.text, s.page
            if i + 1 < len(sents):
                yield f"{s.text} {sents[i + 1].text}", s.page

    def _score(self, claim_terms: list[str], claim: str, window: str) -> tuple[float, list[str]]:
        w_terms = set(content_terms(window))
        total = sum(self.idf(t) for t in claim_terms) or 1.0
        score = sum(self.idf(t) for t in claim_terms if t in w_terms) / total
        flags = []
        c_nums = extract_numbers(claim)
        if c_nums and not c_nums <= extract_numbers(window):
            flags.append("number_mismatch")
        if score >= self.partial and has_negation(claim) != has_negation(window):
            flags.append("negation_mismatch")
        return score, flags

    def _best(self, claim: str, claim_terms: list[str], chunks: Sequence[RetrievedChunk]):
        best = (-1.0, [], None, "", None)  # score, flags, chunk, text, page
        for rc in chunks:
            for text, page in self._windows(rc):
                sc, fl = self._score(claim_terms, claim, text)
                penal = sc - (0.001 * len(fl))
                if penal > best[0]:
                    best = (penal, fl, rc, text, page)
        return best

    def verify(self, claims, retrieved, cited=None) -> list[ClaimVerification]:
        results = []
        for i, claim in enumerate(claims):
            terms = list(dict.fromkeys(content_terms(claim)))
            if not terms:
                results.append(ClaimVerification(i, claim, Verdict.UNSUPPORTED, 0.0, reason="Claim has no checkable content terms.", method=self.name))
                continue
            score, flags, rc, text, page = self._best(claim, terms, retrieved)
            score = max(score, 0.0)
            verdict = _label(score, self.supported, self.partial)
            reason = f"{score:.0%} of the claim's key terms appear in the best evidence sentence."
            if flags and verdict is Verdict.SUPPORTED:
                verdict = Verdict.PARTIAL
            if "number_mismatch" in flags:
                reason += " A number in the claim is not in the evidence."
            if "negation_mismatch" in flags:
                reason += " Negation differs between claim and evidence."
            cited_ok = None
            if cited is not None and i < len(cited) and cited[i]:
                cited_chunks = [r for r in retrieved if r.chunk_id in cited[i]]
                if cited_chunks:
                    cs, cf = self._best(claim, terms, cited_chunks)[:2]
                    cited_ok = cs >= self.partial and "number_mismatch" not in cf
                else:
                    cited_ok = False
            has_ev = rc is not None and verdict is not Verdict.UNSUPPORTED
            results.append(ClaimVerification(
                claim_index=i, claim=claim, verdict=verdict, score=round(score, 3),
                evidence_chunk_id=rc.chunk_id if has_ev else None,
                evidence_text=text if has_ev else None,
                evidence_page=page if has_ev else None,
                evidence_page_label=rc.chunk.page_label(page) if has_ev else None,
                reason=reason, method=self.name, cited_ok=cited_ok,
            ))
        return results


_VERDICT_MAP = {"supported": Verdict.SUPPORTED, "partially_supported": Verdict.PARTIAL, "partial": Verdict.PARTIAL, "unsupported": Verdict.UNSUPPORTED}
_DOWNGRADE = {Verdict.SUPPORTED: Verdict.PARTIAL, Verdict.PARTIAL: Verdict.UNSUPPORTED, Verdict.UNSUPPORTED: Verdict.UNSUPPORTED}


def quote_in_text(quote: str, text: str, min_overlap: float = 0.85) -> bool:
    """True if ``quote`` appears in ``text`` (exact after normalisation, or >= 85% of its tokens in order-free overlap)."""
    q, t = normalize_text(quote).lower(), normalize_text(text).lower()
    if not q:
        return False
    if q in t:
        return True
    q_tok, t_tok = tokenize(q), set(tokenize(t))
    return bool(q_tok) and sum(1 for x in q_tok if x in t_tok) / len(q_tok) >= min_overlap


class LLMClaimVerifier:
    def __init__(self, llm: LLMClient, fallback: LexicalClaimVerifier):
        self.llm = llm
        self.fallback = fallback
        self.name = "llm+validation"

    def verify(self, claims, retrieved, cited=None) -> list[ClaimVerification]:
        lexical = self.fallback.verify(claims, retrieved, cited)  # always computed: sanity check + fallback
        if not claims:
            return []
        assign_passage_ids(retrieved)
        by_pid = {rc.passage_id: rc for rc in retrieved}
        try:
            data = generate_json(self.llm, verify_prompt(list(claims), retrieved), system=VERIFY_SYSTEM)
            verdicts = data.get("verdicts", []) if isinstance(data, dict) else []
        except LLMError as exc:
            log.warning("LLM verification failed (%s); using lexical verifier for all claims.", str(exc)[:120])
            for r in lexical:
                r.method = "lexical-fallback"
            return lexical
        by_claim = {}
        for v in verdicts:
            try:
                by_claim[int(v.get("claim")) - 1] = v
            except (TypeError, ValueError, AttributeError):
                continue
        out: list[ClaimVerification] = []
        for i, claim in enumerate(claims):
            lex = lexical[i]
            v = by_claim.get(i)
            if not v:
                lex.method = "lexical-fallback"
                out.append(lex)
                continue
            verdict = _VERDICT_MAP.get(str(v.get("verdict", "")).strip().lower(), Verdict.UNSUPPORTED)
            rc = by_pid.get(str(v.get("passage", "")).strip().strip("[]"))
            quote = str(v.get("quote", "") or "")
            reason = str(v.get("reason", "") or "")[:300]
            notes = []
            if verdict is not Verdict.UNSUPPORTED:
                if rc is None or not quote_in_text(quote, rc.chunk.text):
                    verdict = _DOWNGRADE[verdict]
                    notes.append("evidence quote could not be found in the passage")
                if lex.score < 0.2 and verdict is not Verdict.UNSUPPORTED:
                    verdict = _DOWNGRADE[verdict]
                    notes.append("almost no lexical overlap with any retrieved evidence")
            page = None
            if rc is not None and verdict is not Verdict.UNSUPPORTED:
                page = next((s.page for s in rc.chunk.sentences if normalize_text(quote).lower()[:40] in normalize_text(s.text).lower()), rc.chunk.page_start)
            cited_ok = lex.cited_ok
            out.append(ClaimVerification(
                claim_index=i, claim=claim, verdict=verdict, score=lex.score,
                evidence_chunk_id=rc.chunk_id if (rc and verdict is not Verdict.UNSUPPORTED) else None,
                evidence_text=quote if (rc and verdict is not Verdict.UNSUPPORTED) else None,
                evidence_page=page,
                evidence_page_label=rc.chunk.page_label(page) if (rc and page and verdict is not Verdict.UNSUPPORTED) else None,
                reason=(reason + (" [" + "; ".join(notes) + "]" if notes else "")).strip(), method=self.name, cited_ok=cited_ok,
            ))
        return out


def summarize_verdicts(claims: Sequence[ClaimVerification]) -> dict[str, float]:
    n = len(claims)
    counts = {v.value: sum(1 for c in claims if c.verdict is v) for v in Verdict}
    return {
        "n_claims": n,
        **counts,
        "supported_ratio": (counts[Verdict.SUPPORTED.value] / n) if n else 0.0,
        "supported_or_partial_ratio": ((counts[Verdict.SUPPORTED.value] + counts[Verdict.PARTIAL.value]) / n) if n else 0.0,
        "unsupported_rate": (counts[Verdict.UNSUPPORTED.value] / n) if n else 0.0,
    }

"""Citation validation and page-level citation construction."""
from __future__ import annotations

from typing import Sequence

from ..models import AnswerSentence, CitationReport, ClaimVerification, RetrievedChunk, Verdict


def validate_citations(sentences: Sequence[AnswerSentence], retrieved: Sequence[RetrievedChunk], raw_cited: Sequence[Sequence[str]] | None = None) -> CitationReport:
    """Check that every cited passage id refers to a passage that was actually retrieved.

    ``raw_cited`` optionally gives the ids exactly as the model wrote them (before invalid ids were
    dropped), so hallucinated ids are reported. Sentences that cite nothing are listed too.
    """
    valid_pids = {rc.passage_id for rc in retrieved}
    valid, invalid, uncited = [], [], []
    for i, s in enumerate(sentences):
        if raw_cited is not None and i < len(raw_cited):
            ids = list(raw_cited[i])
        else:
            ids = list(s.raw_passage_ids or s.passage_ids)
        if not ids:
            uncited.append(i)
        for pid in ids:
            (valid if pid in valid_pids else invalid).append(pid)
    return CitationReport(valid, invalid, uncited, len(valid) + len(invalid))


def citations_from_claims(claims: Sequence[ClaimVerification], retrieved: Sequence[RetrievedChunk]) -> list[dict]:
    """Page-level citations for all supported / partially supported claims (deduplicated)."""
    by_chunk = {rc.chunk_id: rc for rc in retrieved}
    cites: dict[tuple[str, int], dict] = {}
    for c in claims:
        if c.verdict is Verdict.UNSUPPORTED or not c.evidence_chunk_id or c.evidence_page is None:
            continue
        key = (c.evidence_chunk_id, c.evidence_page)
        rc = by_chunk.get(c.evidence_chunk_id)
        entry = cites.setdefault(key, {
            "pdf_page": c.evidence_page, "label": c.evidence_page_label or f"p. {c.evidence_page}",
            "chunk_id": c.evidence_chunk_id, "section": rc.chunk.section if rc else "",
            "quote": c.evidence_text or "", "claim_indices": [],
        })
        entry["claim_indices"].append(c.claim_index)
    return sorted(cites.values(), key=lambda e: (e["pdf_page"], e["chunk_id"]))


def citations_from_sentences(sentences: Sequence[AnswerSentence], retrieved: Sequence[RetrievedChunk]) -> list[dict]:
    """Page-level citations derived from the passages each sentence cited (no verification)."""
    by_pid = {rc.passage_id: rc for rc in retrieved}
    cites: dict[tuple[str, int], dict] = {}
    for i, s in enumerate(sentences):
        for pid in s.passage_ids:
            rc = by_pid.get(pid)
            if rc is None:
                continue
            pages = s.pages or rc.chunk.pages
            for p in pages:
                entry = cites.setdefault((rc.chunk_id, p), {
                    "pdf_page": p, "label": rc.chunk.page_label(p), "chunk_id": rc.chunk_id,
                    "section": rc.chunk.section, "quote": "", "claim_indices": [],
                })
                entry["claim_indices"].append(i)
    return sorted(cites.values(), key=lambda e: (e["pdf_page"], e["chunk_id"]))


def inline_marker(pages_labels: Sequence[str]) -> str:
    labels = list(dict.fromkeys(pages_labels))
    return " [" + "; ".join(labels) + "]" if labels else ""

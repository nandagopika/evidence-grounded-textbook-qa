"""Plain data classes passed between modules (no behaviour beyond (de)serialisation)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Mode(str, Enum):
    """The four systems compared in the evaluation."""

    NO_RAG = "no_rag"                    # 1. Gemini without retrieval
    SEMANTIC_RAG = "semantic_rag"        # 2. dense (FAISS) retrieval + generation
    HYBRID_RAG = "hybrid_rag"            # 3. BM25 + FAISS fused with RRF + generation
    HYBRID_VERIFIED = "hybrid_verified"  # 4. hybrid RAG + sufficiency check + claim verification

    @property
    def label(self) -> str:
        return {
            Mode.NO_RAG: "Gemini without RAG",
            Mode.SEMANTIC_RAG: "Basic semantic RAG",
            Mode.HYBRID_RAG: "Hybrid RAG (BM25 + FAISS, RRF)",
            Mode.HYBRID_VERIFIED: "Hybrid RAG + claim verification",
        }[self]


class Verdict(str, Enum):
    SUPPORTED = "Supported"
    PARTIAL = "Partially Supported"
    UNSUPPORTED = "Unsupported"


@dataclass
class Sentence:
    text: str
    page: int  # 1-based PDF page index
    is_heading: bool = False  # minor heading kept inline in the chunk text (never used as evidence)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    section: str
    page_start: int
    page_end: int
    pages: list[int]
    sentences: list[Sentence]
    n_words: int
    page_labels: dict[str, str] = field(default_factory=dict)  # str(pdf_page) -> printed label

    @property
    def index_text(self) -> str:
        """Text that is embedded / BM25-indexed (section title gives useful context)."""
        return f"{self.section}. {self.text}" if self.section else self.text

    def page_label(self, page: int | None = None) -> str:
        """Human label for a page, e.g. ``p. 3`` or ``p. 3 (PDF p. 5)`` when printed label differs."""
        page = page if page is not None else self.page_start
        printed = self.page_labels.get(str(page))
        if printed and printed != str(page):
            return f"p. {printed} (PDF p. {page})"
        return f"p. {page}"

    def pages_label(self) -> str:
        if self.page_start == self.page_end:
            return self.page_label(self.page_start)
        a, b = self.page_label(self.page_start), self.page_label(self.page_end)
        return f"{a} – {b}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        d = dict(d)
        d["sentences"] = [Sentence(**s) for s in d.get("sentences", [])]
        return cls(**d)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    rank: int
    score: float
    method: str  # dense | sparse | hybrid
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    passage_id: str = ""  # "P1", "P2", ... assigned when building an LLM prompt

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@dataclass
class ProcessedQuery:
    original: str
    language: str  # en | te | other | unknown
    english_text: str
    dense_text: str
    sparse_text: str
    translation_method: str = "none"  # none | gemini | glossary
    translation_degraded: bool = False
    unmatched_terms: list[str] = field(default_factory=list)
    telugu_ratio: float = 0.0


@dataclass
class AnswerSentence:
    text: str
    passage_ids: list[str] = field(default_factory=list)  # ids of RetrievedChunk.passage_id ("P1", ...)
    pages: list[int] = field(default_factory=list)        # exact PDF pages when the generator knows them
    raw_passage_ids: list[str] = field(default_factory=list)  # ids exactly as the model wrote them (to detect invented ids)


@dataclass
class GeneratedAnswer:
    answerable: bool
    sentences: list[AnswerSentence]
    missing_information: str = ""
    raw: str = ""
    generator: str = ""


@dataclass
class ClaimVerification:
    claim_index: int
    claim: str
    verdict: Verdict
    score: float
    evidence_chunk_id: str | None = None
    evidence_text: str | None = None
    evidence_page: int | None = None
    evidence_page_label: str | None = None
    reason: str = ""
    method: str = "lexical"
    cited_ok: bool | None = None  # does a passage the sentence cited actually support it?


@dataclass
class SufficiencyDecision:
    sufficient: bool
    reason: str
    signals: dict[str, Any] = field(default_factory=dict)


@dataclass
class CitationReport:
    valid_ids: list[str]
    invalid_ids: list[str]
    uncited_sentences: list[int]
    total_citations: int

    @property
    def validity(self) -> float:
        return (len(self.valid_ids) / self.total_citations) if self.total_citations else 1.0


@dataclass
class QAResult:
    question: str
    mode: Mode
    language: str
    answer_text: str                      # what the user sees (may be Telugu)
    answer_text_en: str                   # English version (the one that was verified)
    abstained: bool = False
    abstain_reason: str = ""
    sentences: list[AnswerSentence] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    claims: list[ClaimVerification] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)  # page-level citations shown to the user
    citation_report: CitationReport | None = None
    sufficiency: SufficiencyDecision | None = None
    processed_query: ProcessedQuery | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    generator_name: str = ""
    embedder_name: str = ""

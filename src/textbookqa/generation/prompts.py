"""Prompt templates. Kept in one place so they can be reviewed, versioned and cited in the report."""
from __future__ import annotations

from ..models import RetrievedChunk

PROMPT_VERSION = "1.0"

GROUNDED_SYSTEM = """You are a careful teaching assistant that answers questions about a university textbook.
STRICT RULES:
1. Use ONLY the numbered passages provided. Do not use outside knowledge, even if you know the answer.
2. Every sentence of your answer must be directly supported by one or more passages. List their ids in "passages".
3. If the passages do not contain enough information to answer the question, set "answerable" to false and explain briefly in "missing_information". Do not guess.
4. Keep the answer short and factual (2-6 sentences). Copy numbers and technical terms exactly as written in the passages.
5. Answer in English, even if the question is in another language.
6. Never invent passage ids or page numbers. Refer to passages only by their id (P1, P2, ...).
Respond with ONE JSON object and nothing else, in exactly this shape:
{"answerable": true, "sentences": [{"text": "...", "passages": ["P1"]}], "missing_information": ""}"""

NO_RAG_SYSTEM = """You are a teaching assistant answering a question about cloud computing as a textbook would.
Answer concisely and factually in 2-6 sentences, in English. If you do not know, say so briefly."""

SUFFICIENCY_SYSTEM = """You judge whether textbook passages contain enough information to answer a question.
Answer ONLY with JSON: {"answerable": true|false, "reason": "<one short sentence>"}.
Say false if the passages are about a related topic but do not actually state the answer."""

VERIFY_SYSTEM = """You are a strict fact-checking assistant. For each numbered CLAIM, decide whether the PASSAGES support it.
Labels:
- "supported": a passage clearly states or directly entails the whole claim (numbers must match).
- "partially_supported": part of the claim is supported but some detail is missing, vaguer, or not stated.
- "unsupported": no passage supports the claim, or a passage contradicts it.
For supported/partially_supported you MUST give the passage id and an exact short quote (copied word-for-word) from that passage.
Do not use outside knowledge. Respond ONLY with JSON:
{"verdicts": [{"claim": 1, "verdict": "supported", "passage": "P1", "quote": "...", "reason": "..."}]}"""


def assign_passage_ids(retrieved: list[RetrievedChunk]) -> None:
    for i, rc in enumerate(retrieved, 1):
        rc.passage_id = f"P{i}"


def format_passages(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for rc in retrieved:
        c = rc.chunk
        header = f"[{rc.passage_id}] (page {c.pages_label()}" + (f"; section: {c.section}" if c.section else "") + ")"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def grounded_prompt(question: str, retrieved: list[RetrievedChunk], original_question: str | None = None) -> str:
    q = f"Question: {question}"
    if original_question and original_question.strip() != question.strip():
        q = f"Question (original language): {original_question}\nQuestion (English): {question}"
    return f"{q}\n\nPASSAGES:\n{format_passages(retrieved)}\n\nReturn the JSON answer now."


def no_rag_prompt(question: str, original_question: str | None = None) -> str:
    if original_question and original_question.strip() != question.strip():
        return f"Question (original language): {original_question}\nQuestion (English): {question}"
    return f"Question: {question}"


def sufficiency_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    return f"Question: {question}\n\nPASSAGES:\n{format_passages(retrieved)}\n\nDo the passages contain the answer?"


def verify_prompt(claims: list[str], retrieved: list[RetrievedChunk]) -> str:
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    return f"PASSAGES:\n{format_passages(retrieved)}\n\nCLAIMS:\n{numbered}\n\nVerify every claim."

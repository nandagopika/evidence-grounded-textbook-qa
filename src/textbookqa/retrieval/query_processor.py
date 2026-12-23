"""Turn a raw user question into a :class:`ProcessedQuery` (language + per-retriever query text).

Routing rules (the heart of multilingual support):
  * English  -> same text for dense and sparse retrieval.
  * Telugu   -> DENSE retrieval uses the ORIGINAL Telugu text directly (multilingual-e5 embeds
                Telugu and English in one space); SPARSE (BM25) retrieval uses the English
                translation (+ any Latin tokens from the question), because the textbook index
                is lexical English.
"""
from __future__ import annotations

from ..language.detect import detect_language
from ..language.translate import Translator
from ..models import ProcessedQuery
from ..textutils import light_normalize, normalize_text


class QueryProcessor:
    def __init__(self, translator: Translator | None = None):
        self.translator = translator or Translator(None)

    def process(self, question: str) -> ProcessedQuery:
        q = normalize_text(question)            # lexical side: aggressive normalisation
        dense_q = light_normalize(question)     # dense side: the user's original orthography
        lang = detect_language(q)
        if lang.code != "te":
            return ProcessedQuery(
                original=question, language=lang.code, english_text=q, dense_text=dense_q or q, sparse_text=q,
                telugu_ratio=lang.telugu_ratio,
            )
        tr = self.translator.to_english(q)
        sparse = f"{tr.text} {q}".strip()  # keep original tokens too (covers Telugu-language textbooks)
        return ProcessedQuery(
            original=question, language="te", english_text=tr.text or q, dense_text=dense_q or q, sparse_text=sparse,
            translation_method=tr.method, translation_degraded=tr.degraded,
            unmatched_terms=list(tr.unmatched_terms), telugu_ratio=lang.telugu_ratio,
        )

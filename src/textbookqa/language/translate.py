"""Query/answer translation between Telugu and English.

Preference order for Telugu -> English query translation:
  1. Gemini (accurate, general vocabulary), cached on disk.
  2. Offline glossary fallback (limited vocabulary) -> result is flagged ``degraded``.

English -> Telugu translation of final answers needs Gemini; without it the English verified
answer is shown with a note (we never fake a translation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..cache import JsonDiskCache, make_key
from ..generation.llm import LLMClient, LLMError
from ..logging_utils import get_logger
from ..textutils import normalize_text
from .glossary import translate_with_glossary

log = get_logger("translate")

_TE_TO_EN_SYSTEM = (
    "You translate Telugu questions about computer science textbooks into clear English. "
    "Keep technical terms and acronyms (e.g. IaaS, Kubernetes) unchanged. "
    "Output ONLY the English translation, with no quotes or commentary."
)
_EN_TO_TE_SYSTEM = (
    "You translate English textbook answers into natural Telugu. Keep technical terms in English "
    "script (optionally with a Telugu explanation in parentheses on first use). Keep every citation "
    "marker such as [p. 3] or [p. 5-6] exactly unchanged. Output ONLY the Telugu translation."
)


@dataclass
class TranslationResult:
    text: str
    method: str  # "none" | "gemini" | "glossary" | "failed"
    degraded: bool = False
    matched_terms: dict[str, str] = field(default_factory=dict)
    unmatched_terms: list[str] = field(default_factory=list)


class Translator:
    def __init__(self, llm: LLMClient | None = None, cache: JsonDiskCache | None = None):
        self.llm = llm
        self.cache = cache

    def to_english(self, text: str) -> TranslationResult:
        text = normalize_text(text)
        if not text:
            return TranslationResult("", "none")
        if self.llm is not None:
            key = make_key("te-en", getattr(self.llm, "name", ""), text)
            cached = self.cache.get(key) if self.cache else None
            if cached:
                return TranslationResult(cached, "gemini")
            try:
                out = self.llm.generate(text, system=_TE_TO_EN_SYSTEM, temperature=0.0, max_output_tokens=512).strip().strip('"')
                if out:
                    if self.cache:
                        self.cache.set(key, out)
                    return TranslationResult(out, "gemini")
            except LLMError as exc:
                log.warning("LLM query translation failed (%s); falling back to glossary.", str(exc)[:120])
        g = translate_with_glossary(text)
        return TranslationResult(
            text=g.text, method="glossary", degraded=True, matched_terms=g.matched, unmatched_terms=g.unmatched
        )

    def to_telugu(self, english_text: str) -> TranslationResult:
        """Translate a final answer to Telugu. Requires an LLM; otherwise returns method='failed'."""
        if self.llm is None:
            return TranslationResult(english_text, "failed", degraded=True)
        key = make_key("en-te", getattr(self.llm, "name", ""), english_text)
        cached = self.cache.get(key) if self.cache else None
        if cached:
            return TranslationResult(cached, "gemini")
        try:
            out = self.llm.generate(english_text, system=_EN_TO_TE_SYSTEM, temperature=0.0, max_output_tokens=2048).strip()
        except LLMError as exc:
            log.warning("Answer translation to Telugu failed: %s", str(exc)[:120])
            return TranslationResult(english_text, "failed", degraded=True)
        if self.cache and out:
            self.cache.set(key, out)
        return TranslationResult(out or english_text, "gemini" if out else "failed", degraded=not out)

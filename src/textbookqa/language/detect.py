"""Script-based language detection for the two supported languages (English, Telugu).

Telugu has its own Unicode block (U+0C00-U+0C7F) so a character-count heuristic is reliable and
needs no model. Mixed questions such as "IaaS, PaaS మరియు SaaS మధ్య తేడా ఏమిటి?" are classified
as Telugu when Telugu letters make up a meaningful share of all letters.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..textutils import TELUGU_RE

TELUGU_THRESHOLD = 0.25


@dataclass(frozen=True)
class LanguageInfo:
    code: str          # "en" | "te" | "other" | "unknown"
    telugu_ratio: float
    latin_ratio: float

    @property
    def supported(self) -> bool:
        return self.code in {"en", "te"}


def detect_language(text: str) -> LanguageInfo:
    telugu = latin = other = 0
    for ch in text or "":
        if TELUGU_RE.match(ch):
            if ch.isalpha() or "\u0c3e" <= ch <= "\u0c56":  # letters and vowel signs
                telugu += 1
        elif ch.isalpha():
            if ch.isascii() or "\u00c0" <= ch <= "\u024f":
                latin += 1
            else:
                other += 1
    total = telugu + latin + other
    if total == 0:
        return LanguageInfo("unknown", 0.0, 0.0)
    t, l, o = telugu / total, latin / total, other / total
    if o > 0.5:
        return LanguageInfo("other", t, l)
    if t >= TELUGU_THRESHOLD:
        return LanguageInfo("te", t, l)
    return LanguageInfo("en", t, l)

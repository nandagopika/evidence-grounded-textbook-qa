"""Text utilities shared by ingestion, retrieval, verification and evaluation.

Important detail: Python's ``\\w`` does NOT match Telugu vowel signs / virama (Unicode
category Mn/Mc), so a naive ``\\w+`` tokenizer would shred Telugu words. We therefore use an
explicit character class that includes the Telugu block (U+0C00-U+0C7F).
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[\w\u0C00-\u0C7F]+", re.UNICODE)
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")

STOPWORDS_EN = frozenset(
    """a an the and or but if then else of in on at to for from by with without within into onto over
    under between among about as is are was were be been being am do does did done doing have has had
    having it its this that these those there here which who whom whose what when where why how can
    could may might must shall should will would also such than so not no nor only own same too very
    just per via etc eg ie each every both either neither any all some most more less many much other
    another their they them he she his her we our us you your i me my""".split()
)

# Words that appear in questions but carry no topical meaning.
QUESTION_WORDS = frozenset(
    """explain describe define definition difference differences differ differs compare comparison list
    give given example examples briefly mean means meant meaning work works working called name tell
    state mention discuss write short note used use uses using exact exactly tell please""".split()
)

TELUGU_STOPWORDS = frozenset(
    """లో ను కు యొక్క ఒక ఈ ఆ అని ఉంది ఉంటుంది చేస్తుంది చేయండి ఏ అది ఇది అంటే ఏమిటి ఏంటి ఎలా ఎందుకు
    ఎప్పుడు ఎవరు ఎక్కడ ఏవి ఏది మరియు గురించి కోసం మధ్య తో లోని""".split()
)

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}
_NEGATIONS = frozenset({"not", "no", "never", "cannot", "without", "neither", "nor", "none", "unable"})


def normalize_text(text: str) -> str:
    """NFKC-normalise, drop zero-width/soft-hyphen/control characters, collapse spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH)
    text = _CONTROL_RE.sub(" ", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def light_normalize(text: str) -> str:
    """Minimal clean-up for text sent to the embedding model: NFC, control chars and spacing only.

    Unlike :func:`normalize_text` this KEEPS zero-width (non-)joiners, which are part of correct Telugu
    orthography (e.g. ``హైపర్\u200cవైజర్``) and were present in the model's training text.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub(" ", text).replace("\u00a0", " ")
    return re.sub(r"[ \t\n]+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens. Telugu-safe. ``1,000`` is kept as ``1000``."""
    text = normalize_text(text).lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return TOKEN_RE.findall(text)


def stem(token: str) -> str:
    """A deliberately light English stemmer (consistent, not linguistically perfect).

    Non-ASCII tokens (e.g. Telugu) and numbers are returned unchanged.
    """
    w = token
    if len(w) <= 3 or not w.isascii() or w[0].isdigit():
        return w
    if w.endswith("aas"):  # cloud acronyms: IaaS, PaaS, SaaS, FaaS, BaaS, DaaS ... (not plurals)
        return w
    # plural / verb endings
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]
    # -ing / -ed
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            break
    # derivational endings (map related forms to the same stem)
    for suf, rep in (
        ("ization", "iz"), ("isation", "iz"), ("ize", "iz"), ("ise", "iz"),
        ("ability", "abl"), ("ibility", "ibl"), ("able", "abl"), ("ible", "ibl"),
        ("icity", "ic"), ("ation", "at"), ("ment", ""), ("ness", ""), ("ly", ""),
    ):
        if w.endswith(suf) and len(w) - len(suf) + len(rep) >= 4:
            w = w[: -len(suf)] + rep
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def content_terms(text: str, extra_stop: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Stemmed content tokens: stopwords and generic question words removed."""
    out = []
    for tok in tokenize(text):
        if tok in STOPWORDS_EN or tok in QUESTION_WORDS or tok in TELUGU_STOPWORDS or tok in extra_stop:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        out.append(stem(tok))
    return out


def extract_numbers(text: str) -> set[str]:
    """Numbers appearing in text (digits or number words), as canonical strings."""
    nums: set[str] = set()
    for tok in tokenize(text):
        if tok in _NUMBER_WORDS:
            nums.add(_NUMBER_WORDS[tok])
        elif tok[0].isdigit() and tok.replace(".", "", 1).isdigit():
            nums.add(tok.rstrip("0").rstrip(".") if "." in tok else tok)
    return nums


def has_negation(text: str) -> bool:
    toks = set(tokenize(text))
    return bool(toks & _NEGATIONS) or "n't" in text.lower() or "n\u2019t" in text.lower()


_ABBREV = {
    "e.g", "i.e", "etc", "vs", "fig", "figs", "eq", "dr", "mr", "mrs", "ms", "prof", "no", "approx",
    "cf", "al", "inc", "ltd", "u.s", "u.k", "st", "sec", "ch", "vol", "pp", "p",
}
_SENT_BOUNDARY = re.compile(r"([.!?]+[\"')\]]*)\s+(?=[A-Z0-9\"'(\[\u2022\u0C00-\u0C7F])")


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter that respects common abbreviations and list numbering."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for m in _SENT_BOUNDARY.finditer(text):
        end = m.end(1)
        before = text[start : m.start(1)]
        words = before.split()
        last = words[-1].lower().strip("(\"'") if words else ""
        if m.group(1).startswith(".") and len(m.group(1).rstrip("\"')]")) == 1:
            if last in _ABBREV or re.fullmatch(r"[a-z]", last):
                continue
            if re.fullmatch(r"\d{1,2}", last) and len(words) == 1:  # "1. Rehost ..." list marker
                continue
        sentences.append(text[start:end].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def word_count(text: str) -> int:
    return len(text.split())


def strip_citation_markers(text: str) -> str:
    """Remove ``[P1]``, ``[p. 3]``, ``[1]`` style markers from answer text."""
    text = re.sub(r"\[(?:P\d+(?:\s*,\s*P\d+)*)\]", "", text)
    text = re.sub(r"\[(?:pp?\.\s*[\w\u2013\-, ]+)\]", "", text, flags=re.I)
    return re.sub(r"\s{2,}", " ", text).strip()

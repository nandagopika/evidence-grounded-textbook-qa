"""Offline Telugu -> English glossary for cloud-computing questions.

This is a *fallback* used only when Gemini translation is unavailable. It is intentionally small
and domain-specific (question words + cloud terms + a few out-of-scope terms so that out-of-domain
Telugu questions can be tested offline). It matches by **prefix** because Telugu is agglutinative
(e.g. ``క్లౌడ్‌లో`` = "in the cloud" starts with the key ``క్లౌడ్``). Keys of length <= 2 must match
exactly to avoid false prefixes.

It does NOT replace real translation: unknown Telugu words are reported in ``unmatched`` so the
caller can degrade gracefully (e.g. rely on multilingual dense retrieval).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..textutils import TELUGU_RE, normalize_text, tokenize

_RAW: dict[str, str] = {
    # --- question words / function words
    "ఏమిటి": "what", "ఏంటి": "what", "ఏమి": "what", "అంటే": "is", "ఎలా": "how", "ఎందుకు": "why",
    "ఎప్పుడు": "when", "ఎవరు": "who", "ఎక్కడ": "where", "ఏవి": "which", "ఏది": "which",
    "ఎన్ని": "how many", "ఎంత": "how much", "మధ్య": "between", "మరియు": "and", "లో": "in",
    "యొక్క": "of", "గురించి": "about", "కోసం": "for",
    # --- task words
    "నిర్వచించండి": "define", "నిర్వచనం": "definition", "వివరించండి": "explain", "వివరించు": "explain",
    "తేడా": "difference", "పోల్చండి": "compare", "ఉదాహరణ": "example", "జాబితా": "list",
    "ప్రయోజనాలు": "benefits", "ప్రయోజనం": "benefit", "లాభాలు": "benefits", "నష్టాలు": "disadvantages",
    "ప్రమాదాలు": "risks", "సవాళ్ల": "challenges", "సవాళ్ళ": "challenges", "లక్షణాలు": "characteristics",
    "లక్షణం": "characteristic", "రకాలు": "types", "ముఖ్యమైన": "essential", "అవసరమైన": "essential",
    "పనిచేస్తుంది": "works", "పని": "work", "ఉపయోగాలు": "uses", "ఉపయోగిస్తారు": "used",
    "చరిత్ర": "history",
    # --- numbers
    "ఒకటి": "one", "రెండు": "two", "మూడు": "three", "నాలుగు": "four", "ఐదు": "five", "ఆరు": "six",
    # --- cloud computing vocabulary
    "క్లౌడ్": "cloud", "కంప్యూటింగ్": "computing", "కంప్యూటర్": "computer",
    "వర్చువలైజేషన్": "virtualization", "వర్చువల్": "virtual", "మెషిన్": "machine",
    "హైపర్వైజర్": "hypervisor", "కంటైనర్": "container", "సర్వర్లెస్": "serverless",
    "సర్వర్": "server", "సర్వీస్": "service", "సేవ": "service", "మోడల్": "model", "నమూనా": "model",
    "ఇన్ఫ్రాస్ట్రక్చర్": "infrastructure", "ప్లాట్ఫామ్": "platform", "ప్లాట్ఫారమ్": "platform",
    "సాఫ్ట్వేర్": "software", "హార్డ్వేర్": "hardware", "స్టోరేజ్": "storage", "నిల్వ": "storage",
    "డేటాబేస్": "database", "డేటా": "data", "సెంటర్": "center", "నెట్వర్క్": "network",
    "నెట్వర్కింగ్": "networking", "ఇంటర్నెట్": "internet", "భద్రత": "security", "సెక్యూరిటీ": "security",
    "గోప్యత": "privacy", "ఎన్క్రిప్షన్": "encryption", "ప్రైవేట్": "private", "పబ్లిక్": "public",
    "హైబ్రిడ్": "hybrid", "కమ్యూనిటీ": "community", "లోడ్": "load", "బ్యాలెన్సింగ్": "balancing",
    "బ్యాలెన్సర్": "balancer", "ఆటో": "auto", "స్కేలింగ్": "scaling", "స్కేలబిలిటీ": "scalability",
    "ఎలాస్టిసిటీ": "elasticity", "వనరులు": "resources", "వనరు": "resource", "డిమాండ్": "demand",
    "అగ్రిమెంట్": "agreement", "ఒప్పందం": "agreement", "లభ్యత": "availability",
    "అవైలబిలిటీ": "availability", "విశ్వసనీయత": "reliability", "ఖర్చు": "cost", "ధర": "price",
    "చెల్లింపు": "payment", "మైగ్రేషన్": "migration", "బ్యాకప్": "backup", "వెండర్": "vendor",
    "కంటెంట్": "content", "డెలివరీ": "delivery", "ఎడ్జ్": "edge",
    # --- out-of-scope terms (so out-of-domain Telugu questions can be exercised offline)
    "క్వాంటం": "quantum", "క్యూబిట్": "qubit", "బ్లాక్చైన్": "blockchain", "అమెజాన్": "amazon",
    "షేర్": "share",
}

GLOSSARY: dict[str, str] = {normalize_text(k): v for k, v in _RAW.items()}
_KEYS_BY_LENGTH = sorted(GLOSSARY, key=len, reverse=True)


@dataclass
class GlossaryTranslation:
    text: str
    matched: dict[str, str] = field(default_factory=dict)
    unmatched: list[str] = field(default_factory=list)


def lookup_token(token: str) -> str | None:
    """Return the English gloss for a Telugu token (prefix match), or None."""
    for key in _KEYS_BY_LENGTH:
        if len(key) <= 2:
            if token == key:
                return GLOSSARY[key]
        elif token.startswith(key):
            return GLOSSARY[key]
    return None


def translate_with_glossary(text: str) -> GlossaryTranslation:
    """Word-by-word translation; Latin tokens (e.g. IaaS, SaaS) are passed through unchanged."""
    out: list[str] = []
    matched: dict[str, str] = {}
    unmatched: list[str] = []
    for tok in tokenize(text):
        if TELUGU_RE.search(tok):
            gloss = lookup_token(tok)
            if gloss:
                out.append(gloss)
                matched[tok] = gloss
            else:
                unmatched.append(tok)
        else:
            out.append(tok)
    return GlossaryTranslation(" ".join(out), matched, unmatched)

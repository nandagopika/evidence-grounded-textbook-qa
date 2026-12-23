"""LIVE tests - need a real Gemini API key and network. NOT executed by the project author (no network in the build sandbox).

Run on your own machine:
    set GEMINI_API_KEY in .env, then:   RUN_LIVE_TESTS=1 pytest -m live tests/live/test_live_gemini.py
"""
import os

import pytest

from conftest import SAMPLE_DATASET  # noqa: F401
from textbookqa.config import load_settings
from textbookqa.generation.llm import GeminiClient, generate_json
from textbookqa.language.translate import Translator
from textbookqa.models import Mode

pytestmark = pytest.mark.live

if os.environ.get("RUN_LIVE_TESTS") != "1":
    pytest.skip("set RUN_LIVE_TESTS=1 to run live tests", allow_module_level=True)


@pytest.fixture(scope="module")
def llm():
    s = load_settings()
    if not s.has_gemini_key:
        pytest.skip("GEMINI_API_KEY not configured")
    return GeminiClient.from_settings(s)


def test_basic_generation_and_json_mode(llm):
    assert "pong" in llm.generate("Reply with exactly one word: pong", temperature=0.0).lower()
    assert generate_json(llm, 'Return the JSON object {"ok": true} and nothing else.') == {"ok": True}


def test_telugu_to_english_translation(llm):
    out = Translator(llm).to_english("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?")
    assert out.method == "gemini" and "cloud" in out.text.lower()


def test_full_pipeline_with_real_gemini(index, settings, llm):
    from textbookqa.pipelines.factory import build_pipeline
    p = build_pipeline(index, settings, llm=llm)
    ok = p.answer("What is a hypervisor?", Mode.HYBRID_VERIFIED)
    assert not ok.abstained and 8 in {c["pdf_page"] for c in ok.citations}
    te = p.answer("హైపర్‌వైజర్ అంటే ఏమిటి?", Mode.HYBRID_VERIFIED)
    assert not te.abstained and any("\u0c00" <= ch <= "\u0c7f" for ch in te.answer_text)
    assert p.answer("Who won the 2018 FIFA World Cup?", Mode.HYBRID_VERIFIED).abstained
    assert p.answer("What is a hypervisor?", Mode.NO_RAG).answer_text

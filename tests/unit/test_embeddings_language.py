import numpy as np
import pytest

from textbookqa.cache import JsonDiskCache
from textbookqa.config import load_settings
from textbookqa.generation.llm import LLMError, ScriptedLLM
from textbookqa.indexing.embeddings import E5Embedder, OfflineHashingEmbedder, create_embedder
from textbookqa.language.detect import detect_language
from textbookqa.language.glossary import translate_with_glossary
from textbookqa.language.translate import Translator


# ------------------------------------------------------------------ embedders
def test_offline_embedder_is_deterministic_normalised_and_shaped():
    e = OfflineHashingEmbedder(256)
    a, b = e.embed_passages(["cloud storage and backups", "cloud storage and backups"])
    assert a.shape == (256,) and np.allclose(a, b) and np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert e.embed_passages([]).shape == (0, 256) and e.is_test_only


def test_offline_embedder_similarity_orders_sensibly_and_expands_telugu():
    e = OfflineHashingEmbedder()
    q = e.embed_queries(["What is a hypervisor?"])[0]
    related, unrelated = e.embed_passages(["A hypervisor creates virtual machines.", "Spot instances use spare capacity at discounts."])
    assert q @ related > q @ unrelated
    te = e.embed_queries(["హైపర్‌వైజర్ అంటే ఏమిటి?"])[0]   # Telugu glossary expansion
    assert te @ related > te @ unrelated


class _StubModel:
    """Records what the E5 wrapper sends to sentence-transformers (the real model cannot be downloaded here)."""

    def __init__(self):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kw):
        self.calls.append((list(texts), kw))
        return np.tile(np.array([[3.0, 4.0, 0.0, 0.0]]), (len(texts), 1))


def test_e5_wrapper_adds_required_prefixes_and_requests_normalisation():
    stub = _StubModel()
    e = E5Embedder("intfloat/multilingual-e5-base", batch_size=8, model=stub)
    assert e.dim == 4
    out = e.embed_passages(["Cloud computing is on demand."])
    q = e.embed_queries(["క్లౌడ్ అంటే ఏమిటి?"])
    assert stub.calls[0][0] == ["passage: Cloud computing is on demand."]
    assert stub.calls[1][0] == ["query: క్లౌడ్ అంటే ఏమిటి?"]
    assert stub.calls[0][1]["normalize_embeddings"] is True and stub.calls[0][1]["batch_size"] == 8
    assert out.dtype == np.float32 and q.shape == (1, 4)
    assert e.embed_queries([]).shape == (0, 4) and len(stub.calls) == 2  # no model call for empty input
    e.embed_queries(["హైపర్\u200cవైజర్  అంటే"])
    assert stub.calls[2][0] == ["query: హైపర్\u200cవైజర్ అంటే"]          # ZWNJ (correct Telugu orthography) is preserved for the model


def test_create_embedder_backends(monkeypatch):
    s = load_settings(env={"EMBEDDING_BACKEND": "offline"}, load_env_file=False)
    assert isinstance(create_embedder(s), OfflineHashingEmbedder)
    import sys
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # simulate: package missing / model unavailable
    forced = load_settings(env={"EMBEDDING_BACKEND": "e5"}, load_env_file=False)
    with pytest.raises(RuntimeError, match="Could not load"):
        create_embedder(forced)
    auto = create_embedder(load_settings(env={"EMBEDDING_BACKEND": "auto"}, load_env_file=False))
    assert isinstance(auto, OfflineHashingEmbedder) and auto.fallback_reason


# ------------------------------------------------------------------ language detection / translation
@pytest.mark.parametrize("text,code", [
    ("What is cloud computing?", "en"),
    ("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?", "te"),
    ("IaaS, PaaS మరియు SaaS మధ్య తేడా ఏమిటి?", "te"),            # mixed script
    ("What is క్లౌడ్ in the book we use every day?", "en"),       # mostly English
    ("क्लाउड कंप्यूटिंग क्या है?", "other"),                       # Hindi: unsupported
    ("12345 ???", "unknown"), ("", "unknown"),
])
def test_language_detection(text, code):
    assert detect_language(text).code == code


def test_glossary_translation():
    r = translate_with_glossary("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?")
    assert r.text == "cloud computing is what" and not r.unmatched
    r = translate_with_glossary("IaaS, PaaS మరియు SaaS మధ్య తేడా ఏమిటి?")
    assert r.text.startswith("iaas paas and saas between difference")
    r = translate_with_glossary("కంప్యూటింగ్‌లో జెల్లీ")   # suffix attached (prefix match) + unknown word
    assert r.text == "computing" and r.unmatched == ["జెల్లీ"]
    assert translate_with_glossary("లోడ్ బ్యాలెన్సింగ్").text == "load balancing"  # 'లో' (in) must not match inside 'లోడ్'


def test_translator_prefers_llm_caches_and_falls_back(tmp_path):
    llm = ScriptedLLM(lambda p, m: "What is cloud computing?")
    tr = Translator(llm, JsonDiskCache(tmp_path, "t"))
    r1, r2 = tr.to_english("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?"), tr.to_english("క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?")
    assert r1.text == r2.text == "What is cloud computing?" and r1.method == "gemini" and not r1.degraded
    assert len(llm.calls) == 1                                          # second call served from cache
    failing = Translator(ScriptedLLM(lambda p, m: LLMError("boom")))
    r = failing.to_english("క్లౌడ్ అంటే ఏమిటి?")
    assert r.method == "glossary" and r.degraded and "cloud" in r.text


def test_translator_to_telugu_requires_llm():
    assert Translator(None).to_telugu("Hello [p. 3]").method == "failed"
    ok = Translator(ScriptedLLM(lambda p, m: "హలో [p. 3]")).to_telugu("Hello [p. 3]")
    assert ok.method == "gemini" and "[p. 3]" in ok.text
    assert Translator(ScriptedLLM(lambda p, m: LLMError("x"))).to_telugu("Hi").method == "failed"

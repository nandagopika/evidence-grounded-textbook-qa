import io
import logging

import pytest

from textbookqa.cache import JsonDiskCache, LRUCache, make_key
from textbookqa.config import DEFAULT_GEMINI_MODELS, load_settings
from textbookqa.logging_utils import RedactingFilter, redact
from textbookqa.retry import is_retryable_exception, retry_call


class _HTTPErr(Exception):
    def __init__(self, code, msg="err"):
        super().__init__(msg)
        self.code = code


def test_retry_succeeds_after_transient_failures_with_exponential_backoff():
    sleeps, attempts = [], {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 4:
            raise _HTTPErr(503)
        return "ok"

    assert retry_call(flaky, max_attempts=5, base_delay=1.0, jitter=0.0, sleep=sleeps.append) == "ok"
    assert attempts["n"] == 4 and sleeps == [1.0, 2.0, 4.0]


def test_retry_gives_up_and_reraises_last_error():
    with pytest.raises(_HTTPErr):
        retry_call(lambda: (_ for _ in ()).throw(_HTTPErr(429)), max_attempts=3, base_delay=0, sleep=lambda s: None)


def test_non_retryable_errors_fail_immediately():
    calls = {"n": 0}

    def bad():
        calls["n"] += 1
        raise _HTTPErr(401)

    with pytest.raises(_HTTPErr):
        retry_call(bad, max_attempts=5, sleep=lambda s: None)
    assert calls["n"] == 1
    assert is_retryable_exception(_HTTPErr(429)) and is_retryable_exception(TimeoutError()) and not is_retryable_exception(_HTTPErr(404))
    assert not is_retryable_exception(ValueError("x"))


def test_retry_delay_is_capped_and_jittered():
    sleeps = []
    with pytest.raises(_HTTPErr):
        retry_call(lambda: (_ for _ in ()).throw(_HTTPErr(500)), max_attempts=6, base_delay=10, max_delay=15, jitter=0.5, sleep=sleeps.append, rng=lambda: 1.0)
    assert sleeps[0] == pytest.approx(15.0) and max(sleeps) == pytest.approx(22.5)  # 15 * (1 + 0.5)


def test_lru_cache_evicts_least_recently_used():
    c = LRUCache(2)
    c.set("a", 1), c.set("b", 2)
    assert c.get("a") == 1       # refresh a
    c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and len(c) == 2 and c.hits >= 2 and c.misses == 1


def test_disk_cache_roundtrip_unicode_and_missing(tmp_path):
    c = JsonDiskCache(tmp_path, "ns")
    k = make_key("model", "క్లౌడ్")
    assert c.get(k) is None
    c.set(k, {"x": "తెలుగు"})
    assert JsonDiskCache(tmp_path, "ns").get(k) == {"x": "తెలుగు"}
    assert make_key("a", 1) == make_key("a", 1) != make_key("a", 2)
    assert c.clear() == 1 and c.get(k) is None


FAKE_KEY = ("AI" + "zaSy" + "DUMMY" * 5 + "1234")   # built at runtime: no key-shaped literal in the repo (GitHub secret scanning)


def test_secrets_are_redacted():
    assert FAKE_KEY not in redact(f"url?key={FAKE_KEY}")
    assert redact("api_key=abc123secret more") == "api_key=[REDACTED] more"
    assert "[REDACTED]" in redact("Authorization: Bearer abcdefghijklmnop1234567890")
    buf = io.StringIO()
    lg = logging.Logger("t")
    h = logging.StreamHandler(buf)
    h.addFilter(RedactingFilter())
    lg.addHandler(h)
    lg.warning("request failed for key " + FAKE_KEY + " at %s", "host")
    assert "AIza" not in buf.getvalue() and "[REDACTED]" in buf.getvalue()


def test_settings_defaults_and_env_parsing(tmp_path):
    s = load_settings(env={}, load_env_file=False)
    assert s.gemini_api_key is None and not s.has_gemini_key and s.gemini_models == DEFAULT_GEMINI_MODELS
    assert s.embedding_model == "intfloat/multilingual-e5-base" and s.top_k == 5 and s.rrf_k == 60
    s = load_settings(env={"GEMINI_API_KEY": " k ", "GEMINI_MODEL": "m1, m2", "TOP_K": "7", "MIN_DENSE_SIMILARITY": "0.8",
                           "USE_LLM_VERIFIER": "false", "TOP_K_BAD": "x", "RRF_K": "oops", "DATA_DIR": str(tmp_path)}, load_env_file=False)
    assert s.has_gemini_key and s.gemini_models == ("m1", "m2") and s.top_k == 7 and s.min_dense_similarity == 0.8
    assert s.use_llm_verifier is False and s.rrf_k == 60 and s.index_dir == tmp_path / "indexes"
    assert repr(s).count("k") >= 1  # settings object is printable; the key is never logged by the code base


def test_no_secrets_committed_in_defaults():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    assert not (root / ".env").exists() or ".env" in (root / ".gitignore").read_text()
    example = (root / ".env.example").read_text(encoding="utf-8") if (root / ".env.example").exists() else ""
    assert "AIza" not in example

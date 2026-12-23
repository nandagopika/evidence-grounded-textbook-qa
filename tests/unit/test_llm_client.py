import pytest

from textbookqa.cache import JsonDiskCache
from textbookqa.generation.llm import GeminiClient, LLMError, LLMUnavailableError, ScriptedLLM, generate_json, parse_json_response


class _APIError(Exception):
    def __init__(self, code, msg="api error"):
        super().__init__(msg)
        self.code = code


class _Resp:
    def __init__(self, text):
        self.text = text
        self.prompt_feedback = None


class FakeSDKClient:
    """Mimics ``genai.Client``: ``client.models.generate_content(model=, contents=, config=)``."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return _Resp(item)


def make(script, **kw):
    fake = FakeSDKClient(script)
    kw.setdefault("sleep", lambda s: None)
    return GeminiClient("test-key", models=kw.pop("models", ("m-new", "m-old")), client=fake, **kw), fake


def test_requires_api_key():
    with pytest.raises(LLMUnavailableError):
        GeminiClient(None)
    with pytest.raises(LLMUnavailableError):
        GeminiClient("")


def test_success_passes_prompt_system_and_json_mode_using_real_sdk_config_types():
    c, fake = make(["hello"])
    assert c.generate("Q?", system="SYS", json_mode=True, temperature=0.0, max_output_tokens=123) == "hello"
    cfg = fake.calls[0]["config"]                  # built with the installed google-genai types.GenerateContentConfig
    assert fake.calls[0]["model"] == "m-new" and fake.calls[0]["contents"] == "Q?"
    assert cfg.system_instruction == "SYS" and cfg.response_mime_type == "application/json" and cfg.max_output_tokens == 123 and cfg.temperature == 0
    c2, fake2 = make(["x"])
    c2.generate("Q?")
    assert fake2.calls[0]["config"].response_mime_type is None and fake2.calls[0]["config"].system_instruction is None


def test_retries_rate_limits_then_succeeds():
    c, fake = make([_APIError(429), _APIError(503), "finally"], max_retries=4)
    assert c.generate("q") == "finally" and len(fake.calls) == 3 and c.last_model_used == "m-new"


def test_falls_back_to_next_model_when_model_not_found():
    c, fake = make([_APIError(404, "models/m-new is not found"), "from old model"])
    assert c.generate("q") == "from old model" and [x["model"] for x in fake.calls] == ["m-new", "m-old"] and c.last_model_used == "m-old"


def test_all_models_missing_gives_actionable_error():
    c, _ = make([_APIError(404, "model not found")])
    with pytest.raises(LLMError, match="GEMINI_MODEL"):
        c.generate("q")


def test_auth_errors_are_not_retried_and_key_never_leaks_in_message():
    secret = ("AI" + "zaSy" + "DUMMY" * 5 + "1234")   # built at runtime (no key-shaped literal in the repo)
    c, fake = make([_APIError(403, f"API key invalid: {secret}")], max_retries=5)
    with pytest.raises(LLMError) as ei:
        c.generate("q")
    assert len(fake.calls) == 1 and secret not in str(ei.value)


def test_empty_or_blocked_response_raises():
    c, _ = make([""])
    with pytest.raises(LLMError, match="empty"):
        c.generate("q")


def test_disk_cache_avoids_second_call(tmp_path):
    c, fake = make(["cached answer"], cache=JsonDiskCache(tmp_path, "llm"))
    assert c.generate("same prompt") == c.generate("same prompt") == "cached answer"
    assert len(fake.calls) == 1 and c.cache_hits == 1
    c.generate("different prompt")
    assert len(fake.calls) == 2


def test_throttle_sleeps_between_calls():
    sleeps = []
    c, _ = make(["a", "b"], min_interval_s=5.0, sleep=sleeps.append)
    c.generate("one"), c.generate("two")
    assert sleeps and sleeps[0] > 0


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here you go:\n{"a": 1}\nHope this helps', '[{"a": 1}]'])
def test_parse_json_response_tolerates_fences_and_prose(text):
    assert parse_json_response(text) in ({"a": 1}, [{"a": 1}])


def test_parse_json_failure_and_one_repair_attempt():
    with pytest.raises(LLMError):
        parse_json_response("no json here")
    llm = ScriptedLLM(["not json", '{"ok": true}'])
    assert generate_json(llm, "p") == {"ok": True} and len(llm.calls) == 2 and "valid JSON" in llm.calls[1]["prompt"]
    with pytest.raises(LLMError):
        generate_json(ScriptedLLM(["bad", "still bad"]), "p")

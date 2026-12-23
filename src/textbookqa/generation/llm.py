"""LLM access layer.

* :class:`GeminiClient` wraps the official Google GenAI SDK (``google-genai``) with:
  retries + exponential backoff, a model fallback chain, request throttling, an on-disk response
  cache, and API-key redaction in logs.
* :class:`ScriptedLLM` is a deterministic fake used by the test-suite (never used in production).

All components depend only on the tiny :class:`LLMClient` protocol so the LLM can be swapped.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Protocol, Sequence

from ..cache import JsonDiskCache, make_key
from ..config import DEFAULT_GEMINI_MODELS, Settings
from ..logging_utils import get_logger, redact
from ..retry import retry_call

log = get_logger("llm")


class LLMError(RuntimeError):
    """Any failure to obtain a usable LLM response."""


class LLMUnavailableError(LLMError):
    """No API key configured or SDK not installed."""


class LLMClient(Protocol):
    name: str

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> str: ...


def _is_model_not_found(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    msg = str(exc).lower()
    return code == 404 or ("model" in msg and ("not found" in msg or "is not supported" in msg or "no longer available" in msg))


class GeminiClient:
    """Thin, robust wrapper around ``google.genai``."""

    def __init__(
        self,
        api_key: str | None,
        models: Sequence[str] = DEFAULT_GEMINI_MODELS,
        timeout_s: float = 60.0,
        max_retries: int = 4,
        cache: JsonDiskCache | None = None,
        min_interval_s: float = 0.0,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        base_delay: float = 1.0,
    ):
        if not api_key and client is None:
            raise LLMUnavailableError("GEMINI_API_KEY is not configured.")
        self._api_key = api_key
        self.models = tuple(models) or DEFAULT_GEMINI_MODELS
        self.timeout_s = timeout_s
        self.max_retries = max(1, max_retries)
        self.cache = cache
        self.min_interval_s = min_interval_s
        self._client = client
        self._sleep = sleep
        self._base_delay = base_delay
        self._last_call = 0.0
        self.last_model_used: str | None = None
        self.calls = 0
        self.cache_hits = 0

    @property
    def name(self) -> str:
        return f"gemini:{self.last_model_used or self.models[0]}"

    @classmethod
    def from_settings(cls, settings: Settings, api_key: str | None = None, cache: JsonDiskCache | None = None) -> "GeminiClient":
        return cls(
            api_key=api_key or settings.gemini_api_key,
            models=settings.gemini_models,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            cache=cache or JsonDiskCache(settings.cache_dir, "llm"),
            min_interval_s=settings.llm_min_interval_s,
        )

    # ------------------------------------------------------------------ internals
    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:  # pragma: no cover
                raise LLMUnavailableError("The 'google-genai' package is not installed.") from exc
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
        return self._client

    def _throttle(self) -> None:
        if self.min_interval_s > 0:
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = time.monotonic()

    def _build_config(self, system, json_mode, temperature, max_output_tokens):
        from google.genai import types

        kwargs: dict[str, Any] = {"temperature": temperature, "max_output_tokens": max_output_tokens}
        if system:
            kwargs["system_instruction"] = system
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**kwargs)

    def _call_once(self, model, prompt, system, json_mode, temperature, max_output_tokens) -> str:
        self._throttle()
        client = self._get_client()
        config = self._build_config(system, json_mode, temperature, max_output_tokens)
        self.calls += 1
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            feedback = getattr(response, "prompt_feedback", None)
            raise LLMError(f"Gemini returned an empty response (possibly blocked by safety filters). {feedback or ''}".strip())
        return str(text)

    # ------------------------------------------------------------------ public API
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> str:
        key = make_key("gemini", self.models, system, prompt, json_mode, temperature, max_output_tokens)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                return cached
        last_exc: BaseException | None = None
        for model in self.models:
            started = time.perf_counter()
            try:
                text = retry_call(
                    lambda m=model: self._call_once(m, prompt, system, json_mode, temperature, max_output_tokens),
                    max_attempts=self.max_retries,
                    base_delay=self._base_delay,
                    sleep=self._sleep,
                    label=f"gemini[{model}]",
                )
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_model_not_found(exc):
                    log.warning("Gemini model %r unavailable (%s); trying next fallback.", model, redact(str(exc))[:160])
                    continue
                raise LLMError(f"Gemini request failed: {type(exc).__name__}: {redact(str(exc))[:300]}") from exc
            self.last_model_used = model
            log.info("Gemini call ok (model=%s, %.0f ms, %d chars)", model, (time.perf_counter() - started) * 1000, len(text))
            if self.cache is not None:
                self.cache.set(key, text)
            return text
        raise LLMError(
            f"None of the configured Gemini models are available ({', '.join(self.models)}). "
            f"Set GEMINI_MODEL to a current model name. Last error: {redact(str(last_exc))[:200]}"
        )


class ScriptedLLM:
    """Deterministic fake LLM for tests. ``responder`` maps a prompt to a response string."""

    def __init__(self, responder: Callable[[str, dict], str] | Sequence[str], name: str = "scripted"):
        self.name = name
        self._responder = responder
        self.calls: list[dict[str, Any]] = []
        self._i = 0

    def generate(self, prompt, *, system=None, json_mode=False, temperature=0.0, max_output_tokens=2048) -> str:
        meta = {"prompt": prompt, "system": system, "json_mode": json_mode}
        self.calls.append(meta)
        if callable(self._responder):
            out = self._responder(prompt, meta)
        else:
            out = self._responder[min(self._i, len(self._responder) - 1)]
            self._i += 1
        if isinstance(out, Exception):
            raise out
        return out


# ----------------------------------------------------------------------- JSON helpers
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def parse_json_response(text: str) -> Any:
    """Parse JSON from a model response, tolerating code fences and surrounding prose."""
    cleaned = _FENCE_RE.sub("", (text or "").strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start_candidates = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if start_candidates:
        start = min(start_candidates)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError(f"Model did not return valid JSON: {redact(cleaned[:160])!r}")


def generate_json(llm: LLMClient, prompt: str, *, system: str | None = None, max_output_tokens: int = 4096, repair: bool = True) -> Any:
    """Ask for JSON; if parsing fails, ask once more with a stricter instruction."""
    text = llm.generate(prompt, system=system, json_mode=True, temperature=0.0, max_output_tokens=max_output_tokens)
    try:
        return parse_json_response(text)
    except LLMError:
        if not repair:
            raise
        log.warning("Invalid JSON from LLM; retrying once with a strict reminder.")
        text = llm.generate(
            prompt + "\n\nIMPORTANT: respond with a single valid JSON object only. No markdown, no commentary.",
            system=system, json_mode=True, temperature=0.0, max_output_tokens=max_output_tokens,
        )
        return parse_json_response(text)

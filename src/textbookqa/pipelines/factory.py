"""Factories that assemble components from :class:`Settings` (used by the app and scripts)."""
from __future__ import annotations

from ..cache import JsonDiskCache
from ..config import Settings
from ..generation.llm import GeminiClient, LLMClient, LLMUnavailableError
from ..indexing.index_manager import DocumentIndex
from ..logging_utils import get_logger
from .qa_pipeline import QAPipeline

log = get_logger("factory")


def create_llm(settings: Settings, api_key: str | None = None) -> LLMClient | None:
    """Return a Gemini client, or ``None`` when no API key is configured (offline mode)."""
    key = api_key or settings.gemini_api_key
    if not key or not key.strip():
        return None
    try:
        return GeminiClient.from_settings(settings, api_key=key.strip())
    except LLMUnavailableError as exc:
        log.warning("Gemini unavailable: %s", exc)
        return None


def build_pipeline(index: DocumentIndex, settings: Settings, llm: LLMClient | None = None, use_llm: bool = True, api_key: str | None = None) -> QAPipeline:
    if llm is None and use_llm:
        llm = create_llm(settings, api_key)
    cache = JsonDiskCache(settings.cache_dir, "translation")
    return QAPipeline(index, settings, llm=llm if use_llm else None, cache=cache)

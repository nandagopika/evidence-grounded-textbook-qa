"""Shared application wiring used by the Streamlit app and the command-line scripts."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, load_settings
from .documents.manager import DocumentManager
from .indexing.embeddings import Embedder, create_embedder
from .logging_utils import setup_logging
from .pipelines.factory import build_pipeline, create_llm
from .pipelines.qa_pipeline import QAPipeline


@dataclass
class AppContext:
    settings: Settings
    embedder: Embedder
    manager: DocumentManager

    def pipeline(self, doc_id: str, use_llm: bool = True, api_key: str | None = None) -> QAPipeline:
        return build_pipeline(self.manager.load(doc_id), self.settings, use_llm=use_llm, api_key=api_key)

    @property
    def embedder_fallback_reason(self) -> str | None:
        return getattr(self.embedder, "fallback_reason", None)


def create_context(settings: Settings | None = None) -> AppContext:
    settings = settings or load_settings()
    settings.ensure_dirs()
    setup_logging(settings.log_dir, settings.log_level)
    embedder = create_embedder(settings)
    return AppContext(settings, embedder, DocumentManager(settings, embedder))


__all__ = ["AppContext", "create_context", "create_llm"]

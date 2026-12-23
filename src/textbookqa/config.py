"""Central configuration, loaded from environment variables (and an optional .env file).

Nothing secret is ever stored in code. ``GEMINI_API_KEY`` is read from the environment only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GEMINI_MODELS = ("gemini-3.7-flash", "gemini-3.5-flash", "gemini-2.5-flash")


def _get_bool(env, name, default):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(env, name, default):
    raw = env.get(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _get_float(env, name, default):
    raw = env.get(name)
    try:
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """All tunable parameters of the system in one immutable object."""

    # --- LLM (Gemini) ---------------------------------------------------
    gemini_api_key: str | None = None
    gemini_models: tuple[str, ...] = DEFAULT_GEMINI_MODELS  # tried in order on "model not found"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 4
    llm_min_interval_s: float = 0.0  # throttle between calls (free tier rate limits)

    # --- Embeddings -----------------------------------------------------
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_backend: str = "auto"  # auto | e5 | offline
    embedding_batch_size: int = 16

    # --- Paths ----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    results_dir: Path = PROJECT_ROOT / "results"
    log_dir: Path = PROJECT_ROOT / "logs"

    # --- Ingestion / chunking ------------------------------------------
    max_pdf_mb: int = 100
    max_pdf_pages: int = 2000
    chunk_max_words: int = 180
    chunk_min_words: int = 40
    chunk_overlap_words: int = 30

    # --- Retrieval ------------------------------------------------------
    top_k: int = 5
    candidate_k: int = 30  # candidates taken from each retriever before fusion
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    # --- Evidence sufficiency / verification ----------------------------
    min_query_coverage: float = 0.5
    min_dense_similarity: float | None = None  # None -> embedder-specific default
    supported_threshold: float = 0.75
    partial_threshold: float = 0.40
    min_supported_ratio: float = 0.5  # below this share of supported claims we abstain
    use_llm_sufficiency: bool = True
    use_llm_verifier: bool = True

    log_level: str = "INFO"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def sample_dir(self) -> Path:
        return self.data_dir / "sample"

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.upload_dir, self.index_dir, self.cache_dir, self.results_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_settings(env: dict | None = None, load_env_file: bool = True) -> Settings:
    """Build :class:`Settings` from environment variables (and ``.env`` if present)."""
    if env is None:
        if load_env_file and load_dotenv is not None:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
        env = os.environ
    models_raw = env.get("GEMINI_MODEL", "")
    models = tuple(m.strip() for m in models_raw.split(",") if m.strip()) or DEFAULT_GEMINI_MODELS
    min_dense = env.get("MIN_DENSE_SIMILARITY")
    try:
        min_dense_val = float(min_dense) if min_dense not in (None, "") else None
    except ValueError:
        min_dense_val = None
    data_dir = Path(env.get("DATA_DIR") or PROJECT_ROOT / "data")
    s = Settings(
        gemini_api_key=(env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or None),
        gemini_models=models,
        llm_timeout_s=_get_float(env, "LLM_TIMEOUT_SECONDS", 60.0),
        llm_max_retries=_get_int(env, "LLM_MAX_RETRIES", 4),
        llm_min_interval_s=_get_float(env, "GEMINI_MIN_INTERVAL_SECONDS", 0.0),
        embedding_model=env.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        embedding_backend=env.get("EMBEDDING_BACKEND", "auto").strip().lower(),
        embedding_batch_size=_get_int(env, "EMBEDDING_BATCH_SIZE", 16),
        data_dir=data_dir,
        results_dir=Path(env.get("RESULTS_DIR") or PROJECT_ROOT / "results"),
        log_dir=Path(env.get("LOG_DIR") or PROJECT_ROOT / "logs"),
        max_pdf_mb=_get_int(env, "MAX_PDF_MB", 100),
        max_pdf_pages=_get_int(env, "MAX_PDF_PAGES", 2000),
        chunk_max_words=_get_int(env, "CHUNK_MAX_WORDS", 180),
        chunk_min_words=_get_int(env, "CHUNK_MIN_WORDS", 40),
        chunk_overlap_words=_get_int(env, "CHUNK_OVERLAP_WORDS", 30),
        top_k=_get_int(env, "TOP_K", 5),
        candidate_k=_get_int(env, "CANDIDATE_K", 30),
        rrf_k=_get_int(env, "RRF_K", 60),
        min_query_coverage=_get_float(env, "MIN_QUERY_COVERAGE", 0.5),
        min_dense_similarity=min_dense_val,
        supported_threshold=_get_float(env, "SUPPORTED_THRESHOLD", 0.75),
        partial_threshold=_get_float(env, "PARTIAL_THRESHOLD", 0.40),
        min_supported_ratio=_get_float(env, "MIN_SUPPORTED_RATIO", 0.5),
        use_llm_sufficiency=_get_bool(env, "USE_LLM_SUFFICIENCY", True),
        use_llm_verifier=_get_bool(env, "USE_LLM_VERIFIER", True),
        log_level=env.get("LOG_LEVEL", "INFO").upper(),
    )
    return s

"""Logging with automatic redaction of API keys and other secrets."""
from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                      # Google API keys
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)([^\s,;&]+)"),
    re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._\-]{16,})"),
]

_configured = False


def redact(text: str) -> str:
    """Replace anything that looks like an API key or token with ``[REDACTED]``."""
    if not text:
        return text
    out = _SECRET_PATTERNS[0].sub("[REDACTED]", text)
    out = _SECRET_PATTERNS[1].sub(lambda m: m.group(1) + "[REDACTED]", out)
    out = _SECRET_PATTERNS[2].sub(lambda m: m.group(1) + "[REDACTED]", out)
    return out


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        cleaned = redact(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


def setup_logging(log_dir: Path | str | None = None, level: str = "INFO") -> logging.Logger:
    """Configure the ``textbookqa`` logger once (console + rotating file)."""
    global _configured
    logger = logging.getLogger("textbookqa")
    if _configured:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    redactor = RedactingFilter()

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    console.addFilter(redactor)
    logger.addHandler(console)

    if log_dir is not None:
        try:
            path = Path(log_dir)
            path.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(path / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(fmt)
            fh.addFilter(redactor)
            logger.addHandler(fh)
        except OSError:  # read-only file systems (some hosts): console logging is enough
            logger.warning("Could not create log file in %s; logging to console only.", log_dir)
    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger; configures logging on first use."""
    if not _configured:
        from .config import PROJECT_ROOT
        import os

        setup_logging(os.environ.get("LOG_DIR") or PROJECT_ROOT / "logs", os.environ.get("LOG_LEVEL", "INFO"))
    return logging.getLogger(f"textbookqa.{name}")

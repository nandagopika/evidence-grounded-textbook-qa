"""Retry with exponential backoff + jitter (no external dependency)."""
from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

from .logging_utils import get_logger

T = TypeVar("T")
log = get_logger("retry")

RETRYABLE_HTTP_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def is_retryable_exception(exc: BaseException) -> bool:
    """Default policy: retry on rate limits, server errors and network/timeouts."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in RETRYABLE_HTTP_CODES:
        return True
    if isinstance(code, int) and 400 <= code < 500:
        return False  # client errors (bad request, auth, not found) will not fix themselves
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "connect", "network", "transport", "readerror", "remoteprotocol")):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


def retry_call(
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    jitter: float = 0.25,
    should_retry: Callable[[BaseException], bool] = is_retryable_exception,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    label: str = "call",
) -> T:
    """Call ``fn`` until it succeeds or ``max_attempts`` is reached.

    Delay before attempt n+1 is ``min(max_delay, base_delay * 2**(n-1))`` plus up to ``jitter``
    (fraction) random extra. Non-retryable exceptions are raised immediately.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 - we re-raise below
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if attempt >= max_attempts or not should_retry(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += delay * jitter * rng()
            log.warning("%s failed (attempt %d/%d): %s: %s. Retrying in %.1fs",
                        label, attempt, max_attempts, type(exc).__name__, str(exc)[:200], delay)
            sleep(delay)

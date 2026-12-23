"""Small caches: an in-memory LRU and an on-disk JSON cache (atomic writes)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def make_key(*parts: Any) -> str:
    """Stable SHA-256 key from arbitrary JSON-serialisable parts."""
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LRUCache(Generic[K, V]):
    """Thread-safe least-recently-used cache."""

    def __init__(self, max_size: int = 256):
        self.max_size = max(1, max_size)
        self._data: "OrderedDict[K, V]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return default

    def set(self, key: K, value: V) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: K) -> bool:
        return key in self._data


class JsonDiskCache:
    """Persist small JSON values under ``<root>/<namespace>/<key>.json``."""

    def __init__(self, root: Path | str, namespace: str = "default"):
        self.dir = Path(root) / namespace
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.enabled = True
        except OSError:
            self.enabled = False

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        p = self._path(key)
        try:
            with p.open("r", encoding="utf-8") as f:
                return json.load(f)["value"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError, OSError):
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        p = self._path(key)
        try:
            fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"value": value}, f, ensure_ascii=False)
            os.replace(tmp, p)
        except OSError:
            pass

    def clear(self) -> int:
        n = 0
        if self.enabled:
            for p in self.dir.glob("*.json"):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
        return n

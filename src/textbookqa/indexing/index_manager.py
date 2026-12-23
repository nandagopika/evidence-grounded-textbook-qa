"""Build, persist and load the per-document search index (chunks + FAISS + BM25)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from ..cache import LRUCache
from ..config import Settings
from ..ingestion.chunker import chunk_document
from ..ingestion.pdf_extractor import ExtractedDocument
from ..logging_utils import get_logger
from ..models import Chunk
from ..textutils import content_terms
from .bm25 import BM25Index
from .embeddings import Embedder
from .vector_store import FaissStore

log = get_logger("index")
INDEX_FORMAT_VERSION = 1
ProgressFn = Callable[[float, str], None]


class IndexMismatchError(RuntimeError):
    """The stored index was built with a different embedder/format than the one in use."""


@dataclass
class IndexMeta:
    doc_id: str
    filename: str
    n_pages: int
    n_chunks: int
    embedder_name: str
    dim: int
    created_at: str
    chunk_params: dict
    format_version: int = INDEX_FORMAT_VERSION
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    test_only_embedder: bool = False


class DocumentIndex:
    """Everything needed to search one document."""

    def __init__(self, meta: IndexMeta, chunks: list[Chunk], store: FaissStore, embedder: Embedder):
        self.meta = meta
        self.chunks = chunks
        self.store = store
        self.embedder = embedder
        self._by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Index().fit([content_terms(c.index_text) for c in chunks])
        self._qcache: LRUCache[str, np.ndarray] = LRUCache(512)

    @property
    def doc_id(self) -> str:
        return self.meta.doc_id

    def chunk(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    def embed_query(self, text: str) -> np.ndarray:
        cached = self._qcache.get(text)
        if cached is not None:
            return cached
        vec = self.embedder.embed_queries([text])[0]
        self._qcache.set(text, vec)
        return vec

    def dense_search(self, query_text: str, k: int) -> tuple[list[int], list[float]]:
        return self.store.search(self.embed_query(query_text), k)

    def sparse_search(self, query_terms: list[str], k: int) -> tuple[list[int], list[float]]:
        return self.bm25.search(query_terms, k)

    def idf(self, term: str) -> float:
        return self.bm25.idf(term)


def build_index(
    doc: ExtractedDocument,
    embedder: Embedder,
    settings: Settings,
    progress: ProgressFn | None = None,
) -> DocumentIndex:
    """Chunk, embed and index an extracted document (in memory; call :func:`save_index` to persist)."""
    started = time.perf_counter()
    report = progress or (lambda f, m: None)
    report(0.05, "Chunking text ...")
    chunks = chunk_document(doc, settings.chunk_max_words, settings.chunk_min_words, settings.chunk_overlap_words)
    if not chunks:
        raise ValueError("No text chunks could be created from this document.")
    texts = [c.index_text for c in chunks]
    batch = max(8, settings.embedding_batch_size * 2)
    vectors = []
    for start in range(0, len(texts), batch):
        vectors.append(embedder.embed_passages(texts[start : start + batch]))
        report(0.1 + 0.8 * min(1.0, (start + batch) / len(texts)), f"Embedding chunks {min(start + batch, len(texts))}/{len(texts)} ...")
    matrix = np.vstack(vectors).astype(np.float32)
    store = FaissStore(matrix.shape[1])
    store.add(matrix)
    meta = IndexMeta(
        doc_id=doc.doc_id,
        filename=doc.filename,
        n_pages=doc.n_pages,
        n_chunks=len(chunks),
        embedder_name=embedder.name,
        dim=matrix.shape[1],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        chunk_params={"max_words": settings.chunk_max_words, "min_words": settings.chunk_min_words, "overlap_words": settings.chunk_overlap_words},
        warnings=list(doc.warnings),
        stats=dict(doc.stats),
        test_only_embedder=bool(getattr(embedder, "is_test_only", False)),
    )
    report(1.0, "Index ready.")
    log.info("Built index for %s: %d chunks, dim=%d, embedder=%s in %.1fs", doc.filename, len(chunks), meta.dim, embedder.name, time.perf_counter() - started)
    return DocumentIndex(meta, chunks, store, embedder)


def save_index(index: DocumentIndex, directory: Path | str) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    index.store.save(d / "faiss.index")
    with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in index.chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    (d / "meta.json").write_text(json.dumps(asdict(index.meta), ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def read_meta(directory: Path | str) -> IndexMeta | None:
    p = Path(directory) / "meta.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return IndexMeta(**data)
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return None


def load_index(directory: Path | str, embedder: Embedder) -> DocumentIndex:
    d = Path(directory)
    meta = read_meta(d)
    if meta is None:
        raise FileNotFoundError(f"No index found in {d}")
    if meta.format_version != INDEX_FORMAT_VERSION:
        raise IndexMismatchError(f"Index format v{meta.format_version} is not supported (expected v{INDEX_FORMAT_VERSION}). Re-index the document.")
    if meta.embedder_name != embedder.name:
        raise IndexMismatchError(
            f"This document was indexed with '{meta.embedder_name}' but the active embedder is '{embedder.name}'. "
            "Re-index the document (delete it and upload it again) or switch EMBEDDING_BACKEND/EMBEDDING_MODEL back."
        )
    chunks = [Chunk.from_dict(json.loads(line)) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    store = FaissStore.load(d / "faiss.index")
    if store.size != len(chunks):
        raise IndexMismatchError("Index is corrupted (vector count != chunk count). Re-index the document.")
    return DocumentIndex(meta, chunks, store, embedder)

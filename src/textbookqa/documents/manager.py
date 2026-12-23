"""Document registry: upload -> validate -> extract -> chunk -> embed -> index -> persist.

Each document lives in ``<data_dir>/indexes/<doc_id>/`` (``meta.json``, ``chunks.jsonl``,
``faiss.index``); the original PDF is kept in ``<data_dir>/uploads/<doc_id>.pdf``. ``doc_id`` is the
first 12 hex characters of the file's SHA-256, so uploading the same file twice is a no-op.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..indexing.embeddings import Embedder
from ..indexing.index_manager import (
    DocumentIndex, IndexMismatchError, ProgressFn, build_index, load_index, read_meta, save_index,
)
from ..ingestion.pdf_extractor import PDFExtractionError, compute_doc_id, extract_pdf, validate_pdf_bytes
from ..logging_utils import get_logger

log = get_logger("documents")


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    n_pages: int
    n_chunks: int
    embedder_name: str
    created_at: str
    warnings: list[str] = field(default_factory=list)
    compatible: bool = True      # indexed with the currently active embedder?
    test_only_embedder: bool = False


class DocumentManager:
    def __init__(self, settings: Settings, embedder: Embedder):
        self.settings = settings
        self.embedder = embedder
        settings.ensure_dirs()
        self._loaded: dict[str, DocumentIndex] = {}

    def _dir(self, doc_id: str) -> Path:
        return self.settings.index_dir / doc_id

    def list_documents(self) -> list[DocumentRecord]:
        out = []
        for d in sorted(self.settings.index_dir.glob("*")):
            meta = read_meta(d) if d.is_dir() else None
            if meta:
                out.append(DocumentRecord(meta.doc_id, meta.filename, meta.n_pages, meta.n_chunks, meta.embedder_name,
                                          meta.created_at, meta.warnings, meta.embedder_name == self.embedder.name, meta.test_only_embedder))
        return sorted(out, key=lambda r: r.created_at, reverse=True)

    def add_pdf(self, data: bytes, filename: str, progress: ProgressFn | None = None, force: bool = False) -> DocumentRecord:
        """Index a PDF. Raises :class:`PDFExtractionError` with a user-friendly message on bad input."""
        validate_pdf_bytes(data, self.settings.max_pdf_mb)
        doc_id = compute_doc_id(data)
        existing = read_meta(self._dir(doc_id))
        if existing and existing.embedder_name == self.embedder.name and not force:
            log.info("Document %s already indexed (%s); reusing.", filename, doc_id)
            return self._record(existing)
        report = progress or (lambda f, m: None)
        report(0.0, "Extracting text from PDF ...")
        extracted = extract_pdf(data, filename, self.settings.max_pdf_pages, self.settings.max_pdf_mb)
        index = build_index(extracted, self.embedder, self.settings, progress=lambda f, m: report(0.05 + 0.9 * f, m))
        save_index(index, self._dir(doc_id))
        (self.settings.upload_dir / f"{doc_id}.pdf").write_bytes(data)
        self._loaded[doc_id] = index
        report(1.0, "Done.")
        return self._record(index.meta)

    def add_pdf_path(self, path: Path | str, **kw) -> DocumentRecord:
        p = Path(path)
        return self.add_pdf(p.read_bytes(), p.name, **kw)

    def _record(self, meta) -> DocumentRecord:
        return DocumentRecord(meta.doc_id, meta.filename, meta.n_pages, meta.n_chunks, meta.embedder_name, meta.created_at,
                              meta.warnings, meta.embedder_name == self.embedder.name, meta.test_only_embedder)

    def load(self, doc_id: str) -> DocumentIndex:
        if doc_id not in self._loaded:
            self._loaded[doc_id] = load_index(self._dir(doc_id), self.embedder)
        return self._loaded[doc_id]

    def delete(self, doc_id: str) -> bool:
        self._loaded.pop(doc_id, None)
        removed = False
        d = self._dir(doc_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            removed = True
        pdf = self.settings.upload_dir / f"{doc_id}.pdf"
        if pdf.exists():
            pdf.unlink()
        return removed

    def add_sample(self, progress: ProgressFn | None = None) -> DocumentRecord:
        """Index the bundled synthetic sample textbook (generating the PDF if it is missing)."""
        path = self.settings.sample_dir / "sample_cloud_computing.pdf"
        if not path.exists():
            from ..sample_data.make_pdf import build_sample_pdf
            build_sample_pdf(path)
        return self.add_pdf_path(path, progress=progress)


__all__ = ["DocumentManager", "DocumentRecord", "PDFExtractionError", "IndexMismatchError"]

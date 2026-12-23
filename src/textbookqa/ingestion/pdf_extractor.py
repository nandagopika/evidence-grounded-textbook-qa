"""PDF text extraction with PyMuPDF, preserving accurate page metadata.

What this module does
---------------------
* Reads a PDF (bytes or path) and extracts text **per page** (1-based PDF page index).
* Works block-by-block using font information so that headings can be detected.
* Removes running headers/footers (repeated across pages) and standalone page numbers.
* Detects printed page labels (embedded PDF page labels, else numbers found in footers) so that
  citations can show both "p. 3" (printed) and "PDF p. 5" (file index) when they differ.
* Repairs hyphenation at line breaks and normalises Unicode.

Known limitations (documented, not hidden): no OCR (scanned PDFs have no text layer), simple
reading order (``sort=True``), tables/figures are not interpreted.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from ..logging_utils import get_logger
from ..textutils import normalize_text

log = get_logger("pdf")


class PDFExtractionError(Exception):
    """Raised for unreadable, encrypted, oversized or text-less PDFs."""


@dataclass
class TextBlock:
    text: str
    is_heading: bool = False
    level: int = 0  # 1 (largest) .. 3 for headings, 0 for body
    font_size: float = 0.0
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)


@dataclass
class PageData:
    page_number: int  # 1-based index within the PDF file
    page_label: str   # printed page label ("" if unknown)
    blocks: list[TextBlock] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)

    @property
    def n_chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


@dataclass
class ExtractedDocument:
    doc_id: str
    filename: str
    n_pages: int
    pages: list[PageData]
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def page(self, number: int) -> PageData:
        return self.pages[number - 1]

    @property
    def page_labels(self) -> dict[str, str]:
        return {str(p.page_number): p.page_label for p in self.pages if p.page_label}


def compute_doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def validate_pdf_bytes(data: bytes, max_mb: int = 100) -> None:
    """Cheap sanity checks before handing bytes to the PDF parser."""
    if not data:
        raise PDFExtractionError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise PDFExtractionError(f"File is larger than the {max_mb} MB limit.")
    if not data.lstrip()[:1024].startswith(b"%PDF"):
        raise PDFExtractionError("This does not look like a PDF file (missing %PDF header).")


_PAGE_NUM_ONLY = re.compile(r"^\s*(?:page\s+)?(\d{1,4}|[ivxlcdm]{1,7})\s*$", re.I)
_TRAILING_NUM = re.compile(r"(?<![\d.])(\d{1,4})\s*$")
_ROMAN = re.compile(r"^[ivxlcdm]+$", re.I)


def _join_lines(lines: list[str]) -> str:
    """Join physical lines of a block, repairing ``virtu-\\nalization`` style hyphenation."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
        elif re.search(r"[A-Za-z]-$", out) and ln[:1].islower():
            out = out[:-1] + ln  # soft line-break hyphen
        else:
            out += " " + ln
    return normalize_text(out)


def _repeat_key(text: str) -> str:
    """Key for detecting repeated running headers/footers (page numbers -> ``#``)."""
    key = re.sub(r"\d+", "#", normalize_text(text).lower())
    return re.sub(r"(?<=[\s\u2014\u2013|:-])[ivxlcdm]{1,7}\s*$", "#", key)


def extract_pdf(
    source: bytes | str | Path,
    filename: str | None = None,
    max_pages: int = 2000,
    max_mb: int = 100,
) -> ExtractedDocument:
    """Extract structured, page-tagged text from a PDF."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        filename = filename or path.name
    else:
        data = source
        filename = filename or "document.pdf"
    validate_pdf_bytes(data, max_mb=max_mb)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt files raise several different exception types
        raise PDFExtractionError(f"Could not open PDF: {exc}") from exc
    try:
        if doc.needs_pass:
            raise PDFExtractionError("The PDF is password-protected. Please remove the password and retry.")
        n_pages = doc.page_count
        if n_pages == 0:
            raise PDFExtractionError("The PDF has no pages.")
        if n_pages > max_pages:
            raise PDFExtractionError(f"The PDF has {n_pages} pages; the limit is {max_pages}.")

        raw_pages: list[dict] = []
        size_counter: Counter = Counter()
        for pno in range(n_pages):
            page = doc[pno]
            height = float(page.rect.height) or 1.0
            blocks = []
            for b in page.get_text("dict", sort=True).get("blocks", []):
                if b.get("type") != 0:
                    continue
                lines, sizes, bold_chars, chars = [], [], 0, 0
                for ln in b.get("lines", []):
                    txt = "".join(s.get("text", "") for s in ln.get("spans", []))
                    if not txt.strip():
                        continue
                    lines.append(txt)
                    for s in ln["spans"]:
                        n_ch = len(s.get("text", "").strip())
                        if not n_ch:
                            continue
                        size = round(float(s.get("size", 0)) * 2) / 2
                        sizes.append((size, n_ch))
                        size_counter[size] += n_ch
                        chars += n_ch
                        if (int(s.get("flags", 0)) & 16) or "bold" in str(s.get("font", "")).lower():
                            bold_chars += n_ch
                if not lines or not chars:
                    continue
                dominant = Counter()
                for sz, n_ch in sizes:
                    dominant[sz] += n_ch
                blocks.append({
                    "lines": lines,
                    "text": _join_lines(lines),
                    "bbox": tuple(b["bbox"]),
                    "size": dominant.most_common(1)[0][0],
                    "bold_ratio": bold_chars / chars,
                    "n_lines": len(lines),
                })
            label = ""
            try:
                label = (page.get_label() or "").strip()
            except Exception:
                label = ""
            raw_pages.append({"number": pno + 1, "height": height, "blocks": blocks, "embedded_label": label})
    finally:
        doc.close()

    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0

    # ---- running header / footer detection --------------------------------------------
    margin_keys: Counter = Counter()
    for p in raw_pages:
        h = p["height"]
        seen = set()
        for blk in p["blocks"]:
            y0, y1 = blk["bbox"][1], blk["bbox"][3]
            blk["zone"] = "header" if y1 <= 0.10 * h else "footer" if y0 >= 0.90 * h else "body"
            if blk["zone"] != "body" and blk["n_lines"] <= 3:
                k = _repeat_key(blk["text"])
                if k and k not in seen:
                    seen.add(k)
                    margin_keys[k] += 1
    min_repeat = max(2, int(0.4 * len(raw_pages))) if len(raw_pages) >= 3 else 2
    repeated = {k for k, c in margin_keys.items() if c >= min_repeat}

    removed_margin = 0
    detected_numbers: dict[int, int] = {}
    pages: list[PageData] = []
    for p in raw_pages:
        kept: list[TextBlock] = []
        for blk in p["blocks"]:
            text = blk["text"]
            if blk["zone"] != "body" and blk["n_lines"] <= 3:
                is_repeated = _repeat_key(text) in repeated
                is_pagenum = bool(_PAGE_NUM_ONLY.match(text))
                if is_repeated or is_pagenum:
                    removed_margin += 1
                    if blk["zone"] == "footer" or is_pagenum:
                        m = _TRAILING_NUM.search(text)
                        if m and not _ROMAN.match(text.strip()):
                            detected_numbers.setdefault(p["number"], int(m.group(1)))
                    continue
            words = text.split()
            ends_sentence = text.rstrip().endswith((".", "?", "!", ":", ";", ","))
            is_heading = False
            level = 0
            if blk["n_lines"] <= 3 and 0 < len(words) <= 18 and not ends_sentence and not text.isdigit():
                ratio = blk["size"] / body_size if body_size else 1.0
                numbered = bool(re.match(r"^(chapter|section|unit)\s+\d+|^\d+(\.\d+){0,3}[.)]?\s+\S", text, re.I))
                if ratio >= 1.12 or (blk["bold_ratio"] >= 0.8 and len(words) <= 12) or (numbered and ratio >= 1.0 and len(words) <= 12 and blk["bold_ratio"] >= 0.5):
                    is_heading = True
                    level = 1 if ratio >= 1.5 else 2 if ratio >= 1.25 else 3
            kept.append(TextBlock(text=text, is_heading=is_heading, level=level, font_size=blk["size"], bbox=blk["bbox"]))
        pages.append(PageData(page_number=p["number"], page_label=p["embedded_label"], blocks=kept))

    # ---- printed page labels ------------------------------------------------------------
    warnings: list[str] = []
    if not any(p.page_label for p in pages) and detected_numbers:
        offsets = Counter(n - pno for pno, n in detected_numbers.items())
        offset, support = offsets.most_common(1)[0]
        if support >= max(2, int(0.6 * len(detected_numbers))):
            for p in pages:
                label = p.page_number + offset
                if label >= 1:
                    p.page_label = str(label)
            log.info("Detected constant printed-page offset %+d from footers (%d pages)", offset, support)
        else:
            warnings.append("Printed page numbers were found but are inconsistent; using PDF page numbers only.")

    empty = [p.page_number for p in pages if p.n_chars < 20]
    if len(empty) == len(pages):
        raise PDFExtractionError(
            "No extractable text found. This looks like a scanned PDF (images only). "
            "OCR is not included; please use a text-based PDF."
        )
    if empty:
        shown = ", ".join(map(str, empty[:10])) + ("…" if len(empty) > 10 else "")
        warnings.append(f"{len(empty)} page(s) have no extractable text (e.g. scanned images, blank pages): {shown}.")

    stats = {
        "n_pages": n_pages,
        "n_blocks": sum(len(p.blocks) for p in pages),
        "n_headings": sum(1 for p in pages for b in p.blocks if b.is_heading),
        "n_chars": sum(p.n_chars for p in pages),
        "body_font_size": body_size,
        "removed_margin_blocks": removed_margin,
        "pages_without_text": empty,
    }
    log.info("Extracted %s: %d pages, %d headings, %d margin blocks removed", filename, n_pages, stats["n_headings"], removed_margin)
    return ExtractedDocument(doc_id=compute_doc_id(data), filename=filename, n_pages=n_pages, pages=pages, warnings=warnings, stats=stats)

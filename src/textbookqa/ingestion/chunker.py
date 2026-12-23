"""Section- and sentence-aware chunking with exact page metadata.

Design
------
* The document is flattened to a stream of *units*: headings and sentences, each tagged with the
  PDF page it came from.
* **Major headings** (level 1-2, e.g. chapter titles) force a chunk boundary, so a chunk never mixes
  two chapters. **Minor headings** (level 3, e.g. "3.1 Infrastructure as a Service") do not force a
  boundary; their text is kept inline in the chunk, which helps retrieval ("IaaS" appears in the
  chunk even if the body text only says "it").
* Sentences are packed up to ``max_words``; the next chunk starts with up to ``overlap_words`` of
  trailing sentences (context overlap) so that answers spanning a boundary remain retrievable.
* A short final piece of a section is merged into the previous chunk instead of becoming a tiny
  chunk.
* Chunks may span page boundaries. Every chunk stores per-sentence page numbers, so evidence can be
  cited at the exact page even when a chunk spans two pages.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..logging_utils import get_logger
from ..models import Chunk, Sentence
from ..textutils import split_sentences, word_count
from .pdf_extractor import ExtractedDocument

log = get_logger("chunker")
MAJOR_HEADING_MAX_LEVEL = 2
# Table-of-contents entries use dot leaders ("Chapter 3 ........ 45"); they would pollute retrieval.
_TOC_LINE = re.compile(r"(?:\.{3,}|\u2026|(?:\.\s){3,})\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$", re.I)


def is_toc_line(text: str) -> bool:
    return bool(_TOC_LINE.search(text.strip()))


@dataclass
class _Draft:
    section: str   # full heading path at chunk start (for display / embedding context)
    major: str     # path of major headings only (used to decide merging)
    sentences: list[Sentence]


def _hard_split(text: str, page: int, max_words: int) -> list[Sentence]:
    words = text.split()
    return [Sentence(" ".join(words[i : i + max_words]), page) for i in range(0, len(words), max_words)]


def chunk_document(
    doc: ExtractedDocument,
    max_words: int = 180,
    min_words: int = 40,
    overlap_words: int = 30,
) -> list[Chunk]:
    if max_words < 20:
        raise ValueError("max_words must be at least 20")
    overlap_words = max(0, min(overlap_words, max_words // 2))

    drafts: list[_Draft] = []
    stack: dict[int, str] = {}
    cur: list[Sentence] = []
    n_overlap = 0
    chunk_section = ""
    chunk_major = ""
    toc_lines_skipped = 0

    def path(max_level: int = 99) -> str:
        return " > ".join(stack[k] for k in sorted(stack) if k <= max_level)

    def words_of(sents: list[Sentence]) -> int:
        return sum(word_count(s.text) for s in sents)

    def flush(end_of_section: bool) -> None:
        nonlocal cur, n_overlap, chunk_section, chunk_major
        if len(cur) <= n_overlap:  # only carried-over overlap, nothing new
            cur, n_overlap = [], 0
            return
        new = cur[n_overlap:]
        merged = False
        if (
            end_of_section
            and drafts
            and drafts[-1].major == chunk_major
            and words_of(new) < min_words
            and words_of(drafts[-1].sentences) + words_of(new) <= int(1.3 * max_words)
        ):
            drafts[-1].sentences.extend(new)
            merged = True
        if not merged:
            drafts.append(_Draft(chunk_section, chunk_major, list(cur)))
        if end_of_section:
            cur, n_overlap = [], 0
        else:
            tail: list[Sentence] = []
            total = 0
            for s in reversed(cur):
                w = word_count(s.text)
                if total + w > overlap_words:
                    break
                tail.insert(0, s)
                total += w
            cur, n_overlap = tail, len(tail)
            chunk_section, chunk_major = path(), path(MAJOR_HEADING_MAX_LEVEL)

    def add(piece: Sentence) -> None:
        nonlocal cur, n_overlap, chunk_section, chunk_major
        if not cur:
            chunk_section, chunk_major = path(), path(MAJOR_HEADING_MAX_LEVEL)
        if words_of(cur) + word_count(piece.text) > max_words:
            if len(cur) > n_overlap:
                flush(end_of_section=False)
            else:  # overlap + this piece is too big: drop the overlap
                cur, n_overlap = [], 0
                chunk_section, chunk_major = path(), path(MAJOR_HEADING_MAX_LEVEL)
        cur.append(piece)

    for page in doc.pages:
        for blk in page.blocks:
            if blk.is_heading:
                for lvl in [k for k in stack if k >= blk.level]:
                    del stack[lvl]
                stack[blk.level] = blk.text.strip()
                if blk.level <= MAJOR_HEADING_MAX_LEVEL:
                    flush(end_of_section=True)
                else:
                    add(Sentence(blk.text.strip(), page.page_number, is_heading=True))  # keep minor heading inline
                continue
            if is_toc_line(blk.text):
                toc_lines_skipped += 1
                continue
            for sent in split_sentences(blk.text):
                pieces = (
                    _hard_split(sent, page.page_number, max_words)
                    if word_count(sent) > max_words
                    else [Sentence(sent, page.page_number)]
                )
                for piece in pieces:
                    add(piece)
    flush(end_of_section=True)
    if toc_lines_skipped:
        log.info("Skipped %d table-of-contents line(s) while chunking", toc_lines_skipped)

    labels = doc.page_labels
    chunks: list[Chunk] = []
    for i, d in enumerate(drafts):
        pages = sorted({s.page for s in d.sentences})
        text = " ".join(s.text for s in d.sentences)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-c{i:04d}",
                doc_id=doc.doc_id,
                index=i,
                text=text,
                section=d.section,
                page_start=pages[0],
                page_end=pages[-1],
                pages=pages,
                sentences=d.sentences,
                n_words=word_count(text),
                page_labels={str(p): labels[str(p)] for p in pages if str(p) in labels},
            )
        )
    return chunks

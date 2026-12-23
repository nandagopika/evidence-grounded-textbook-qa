import re

import pytest

from textbookqa.ingestion.chunker import chunk_document, is_toc_line
from textbookqa.textutils import normalize_text


@pytest.fixture(scope="module")
def chunks(extracted):
    return chunk_document(extracted, 180, 40, 30)


def test_chunk_size_limits(chunks):
    assert all(c.n_words <= int(1.3 * 180) for c in chunks)
    assert sum(c.n_words for c in chunks) > 3000 and len(chunks) >= 25


def test_page_metadata_is_exact(chunks, extracted):
    """Every sentence must really be on the page it claims, and chunk page ranges must match."""
    for c in chunks:
        assert c.page_start == min(c.pages) and c.page_end == max(c.pages)
        for s in c.sentences:
            page_text = normalize_text(extracted.page(s.page).text)
            assert normalize_text(s.text) in re.sub(r"\s+", " ", page_text), (c.chunk_id, s.page, s.text[:50])


def test_some_chunks_span_pages_and_cite_exact_sentence_pages(chunks):
    multi = [c for c in chunks if len(c.pages) > 1]
    assert multi, "expected chunks that cross page boundaries (chapters 3, 5 and 10 span two pages)"
    for c in multi:
        assert {s.page for s in c.sentences} == set(c.pages)


def test_chunks_never_mix_chapters(chunks):
    for c in chunks:
        chapters = set(re.findall(r"Chapter \d+", c.text))
        assert len(chapters) <= 1


def test_overlap_between_consecutive_chunks(chunks):
    """Size-based splits within a chapter carry up to `overlap_words` of trailing context into the next chunk."""
    shared = 0
    for a, b in zip(chunks, chunks[1:]):
        overlap = []
        for x, y in zip(reversed(a.sentences), reversed(b.sentences)):  # noqa: B905
            pass
        for i in range(1, min(len(a.sentences), len(b.sentences)) + 1):
            if [s.text for s in a.sentences[-i:]] == [s.text for s in b.sentences[:i]]:
                overlap = a.sentences[-i:]
        if overlap:
            shared += 1
            assert sum(len(s.text.split()) for s in overlap) <= 30
    assert shared >= 3


def test_toc_lines_excluded_and_headings_flagged(chunks):
    assert not any("..." in c.text and "Chapter" in c.text for c in chunks)
    assert is_toc_line("Chapter 3: Cloud Service Models ... 3") and not is_toc_line("It costs 3 dollars.")
    minor = [s for c in chunks for s in c.sentences if s.is_heading]
    assert any(s.text.startswith("5.2") for s in minor)


def test_printed_labels_in_chunk_metadata(chunks):
    c = next(c for c in chunks if c.pages == [8])
    assert c.page_labels["8"] == "6"
    assert c.page_label(8) == "p. 6 (PDF p. 8)"


def test_very_long_sentence_is_hard_split(extracted):
    from textbookqa.ingestion.pdf_extractor import ExtractedDocument, PageData, TextBlock

    long = " ".join(["word"] * 500) + "."
    doc = ExtractedDocument("d", "d.pdf", 1, [PageData(1, "", [TextBlock(long)])])
    out = chunk_document(doc, 100, 20, 10)
    assert len(out) >= 5 and all(c.n_words <= 130 for c in out)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_document(None, max_words=5)  # type: ignore[arg-type]

import pymupdf
import pytest

from textbookqa.ingestion.pdf_extractor import PDFExtractionError, compute_doc_id, extract_pdf, validate_pdf_bytes


def test_page_count_and_page_wise_text(extracted):
    assert extracted.n_pages == 20 and len(extracted.pages) == 20
    # known content must be on the known page (accurate page metadata)
    assert "hypervisor" in extracted.page(8).text.lower()
    assert "52.6 minutes" in extracted.page(16).text
    assert "52.6 minutes" not in extracted.page(8).text
    assert "AWS Snowball" in extracted.page(19).text


def test_running_headers_and_footers_removed(extracted):
    for p in extracted.pages:
        assert "software testing only" not in p.text          # running header
        assert "Principles and Practice \u2014" not in p.text  # footer with page number
    assert extracted.stats["removed_margin_blocks"] >= 38


def test_printed_page_labels_differ_from_pdf_index(extracted):
    assert extracted.page(1).page_label == "i" and extracted.page(2).page_label == "ii"
    assert extracted.page(3).page_label == "1" and extracted.page(8).page_label == "6" and extracted.page(20).page_label == "18"


def test_headings_detected(extracted):
    heads = [b.text for p in extracted.pages for b in p.blocks if b.is_heading]
    assert "Chapter 5: Virtualization and Hypervisors" in heads
    assert "5.2 Type 1 and Type 2 Hypervisors" in heads
    chapter = next(b for b in extracted.page(8).blocks if b.text.startswith("Chapter 5"))
    assert chapter.level == 1


def test_doc_id_is_deterministic_content_hash(sample_pdf):
    data = sample_pdf.read_bytes()
    assert compute_doc_id(data) == compute_doc_id(bytes(data)) and len(compute_doc_id(data)) == 12
    assert compute_doc_id(data) != compute_doc_id(data + b"x")


def _make_pdf(pages, **save_kw) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 100, 520, 700), text, fontsize=11)
    return doc.tobytes(**save_kw)


def test_hyphenation_repaired_across_lines():
    data = _make_pdf(["The virtu-\nalization layer is important for modern data centres and for the cloud."])
    text = extract_pdf(data).page(1).text
    assert "virtualization" in text and "virtu- alization" not in text


def test_pdf_without_text_layer_is_rejected_with_clear_message():
    with pytest.raises(PDFExtractionError, match="scanned"):
        extract_pdf(_make_pdf(["", ""]))


def test_partially_empty_pdf_warns_but_works():
    doc = extract_pdf(_make_pdf(["Cloud computing provides elastic resources to many tenants.", ""]))
    assert doc.n_pages == 2 and any("no extractable text" in w for w in doc.warnings)


@pytest.mark.parametrize("data,msg", [(b"", "empty"), (b"hello world, not a pdf", "PDF"), (b"%PDF-1.7 garbage that is not valid", "open")])
def test_invalid_files_give_friendly_errors(data, msg):
    with pytest.raises(PDFExtractionError, match=msg):
        extract_pdf(data)


def test_password_protected_pdf_rejected():
    data = _make_pdf(["Secret text of a protected document for the test."], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(PDFExtractionError, match="password"):
        extract_pdf(data)


def test_size_and_page_limits():
    with pytest.raises(PDFExtractionError, match="limit"):
        validate_pdf_bytes(b"%PDF" + b"0" * (2 * 1024 * 1024), max_mb=1)
    with pytest.raises(PDFExtractionError, match="limit"):
        extract_pdf(_make_pdf(["a b c d e f g h i j", "k l m n o p q r s t"]), max_pages=1)

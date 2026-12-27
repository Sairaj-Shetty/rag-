"""Unit tests for PDF validation and page-by-page extraction."""

import pytest

from app.services.pdf_processor import PdfProcessor, PdfValidationError


@pytest.fixture
def processor(settings):
    return PdfProcessor(settings)


def test_extracts_text_with_correct_page_numbers(processor, make_pdf):
    pages = [
        "Alpha page explains the annual leave policy: employees receive twenty one paid days off.",
        "Beta page summarises the revenue result for the year with the main business segments.",
        "Gamma page lists the risk factors that the company mentions in its latest report.",
    ]
    pdf_path = make_pdf(pages=pages)
    result = processor.extract_pages(pdf_path.read_bytes())

    assert result.total_pdf_pages == 3
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert "Alpha page explains" in result.pages[0].text
    assert "Beta page summarises" in result.pages[1].text
    assert "Gamma page lists" in result.pages[2].text


def test_blank_pages_are_skipped_but_page_count_is_preserved(processor, make_pdf):
    pages = [
        "First page explains the annual leave policy for all employees together with the "
        "unused leave carry forward rules in detail.",
        "",
        "Third page describes the revenue result, the growth percentage and the main "
        "business segments of the company.",
    ]
    pdf_path = make_pdf(pages=pages)
    result = processor.extract_pages(pdf_path.read_bytes())

    assert result.total_pdf_pages == 3
    assert [p.page_number for p in result.pages] == [1, 3]


def test_rejects_non_pdf_files(processor):
    with pytest.raises(PdfValidationError) as excinfo:
        processor.validate("notes.txt", b"hello world, definitely not a pdf")
    assert excinfo.value.code == "not_a_pdf"


def test_rejects_fake_pdf_extension_with_wrong_magic_bytes(processor):
    with pytest.raises(PdfValidationError) as excinfo:
        processor.validate("fake.pdf", b"PK\x03\x04 this is a zip renamed to pdf")
    assert excinfo.value.code == "not_a_pdf"


def test_rejects_oversized_files(processor, settings, make_pdf):
    settings.max_upload_mb = 0  # force the limit to 0 bytes
    pdf_path = make_pdf()
    with pytest.raises(PdfValidationError) as excinfo:
        processor.validate("sample.pdf", pdf_path.read_bytes())
    assert excinfo.value.code == "too_large"


def test_rejects_encrypted_pdfs(processor, make_pdf):
    pdf_path = make_pdf(encrypt="topsecret")
    with pytest.raises(PdfValidationError) as excinfo:
        processor.extract_pages(pdf_path.read_bytes())
    assert excinfo.value.code == "encrypted"


def test_rejects_unreadable_pdfs(processor):
    # Structurally broken bytes: PyMuPDF cannot open them at all.
    broken = b"%PDF-1.7\n" + b"\x00" * 300 + b"trailer\n%%EOF"
    with pytest.raises(PdfValidationError) as excinfo:
        processor.extract_pages(broken)
    assert excinfo.value.code == "unreadable"


def test_rejects_scanned_image_only_pdfs(processor, make_pdf):
    # Blank pages = no text layer at all -> treated as scanned.
    pdf_path = make_pdf(pages=["", "", ""])
    with pytest.raises(PdfValidationError) as excinfo:
        processor.extract_pages(pdf_path.read_bytes())
    assert excinfo.value.code == "scanned_pdf"


def test_rejects_pdfs_above_page_limit(processor, settings, make_pdf):
    settings.max_pdf_pages = 2
    pdf_path = make_pdf(pages=["One.", "Two.", "Three."])
    with pytest.raises(PdfValidationError) as excinfo:
        processor.extract_pages(pdf_path.read_bytes())
    assert excinfo.value.code == "too_many_pages"

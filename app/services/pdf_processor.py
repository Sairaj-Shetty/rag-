"""PDF validation and page-by-page text extraction using PyMuPDF.

Key design decisions:
- Extraction is done strictly page by page, so the 1-based page number a reader
  shows is preserved all the way into chunk metadata and citations.
- Uploaded bytes are processed in memory; no temp files are written.
- Encrypted, unreadable, oversized and image-only (scanned) PDFs are rejected
  with clear, user-facing error messages.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf  # PyMuPDF

from app.config import Settings
from app.services.text_cleaner import TextCleaner


@dataclass(frozen=True)
class ExtractedPage:
    """Text of one PDF page. ``page_number`` is 1-based, as shown in a reader."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    pages: list[ExtractedPage]   # pages that actually contain text
    total_pdf_pages: int         # real page count of the PDF (for the UI)
    text_chars: int              # raw characters extracted before cleaning


class PdfValidationError(Exception):
    """Raised when an uploaded file cannot be used. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class PdfProcessor:
    """Validate uploads and extract cleaned text, one page at a time."""

    _PDF_MAGIC = b"%PDF-"

    def __init__(self, settings: Settings, cleaner: TextCleaner | None = None) -> None:
        self._settings = settings
        self._cleaner = cleaner or TextCleaner()

    # ---------------------------------------------------------------- validation
    def validate(self, filename: str, data: bytes) -> None:
        """Cheap checks before any parsing. Raises PdfValidationError."""
        s = self._settings
        if not filename.lower().endswith(".pdf") or not data.startswith(self._PDF_MAGIC):
            raise PdfValidationError(
                "not_a_pdf", "Only PDF files are supported. Please upload a valid PDF."
            )
        if len(data) == 0:
            raise PdfValidationError("empty_file", "The uploaded file is empty.")
        if len(data) > s.max_upload_bytes:
            raise PdfValidationError(
                "too_large",
                f"File is {len(data) / (1024 * 1024):.1f} MB. The limit is {s.max_upload_mb} MB.",
            )

    # ---------------------------------------------------------------- extraction
    def extract_pages(self, data: bytes) -> ExtractionResult:
        """Open the PDF from bytes and return cleaned text for every page."""
        s = self._settings
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # corrupt file, not a PDF, etc.
            raise PdfValidationError(
                "unreadable", "The PDF could not be opened. It may be corrupt or invalid."
            ) from exc

        try:
            if doc.needs_pass and not doc.authenticate(""):
                raise PdfValidationError(
                    "encrypted",
                    "This PDF is password-protected. Remove the password and upload again.",
                )
            if doc.page_count == 0:
                raise PdfValidationError("unreadable", "The PDF has no pages.")
            if doc.page_count > s.max_pdf_pages:
                raise PdfValidationError(
                    "too_many_pages",
                    f"This PDF has {doc.page_count} pages. The limit is {s.max_pdf_pages}.",
                )

            pages: list[ExtractedPage] = []
            total_chars = 0
            for index, page in enumerate(doc, start=1):
                raw = page.get_text("text")
                total_chars += len(raw)
                cleaned = self._cleaner.clean(raw)
                if cleaned:  # blank/image pages produce no chunk
                    pages.append(ExtractedPage(page_number=index, text=cleaned))

            if total_chars < s.scanned_min_total_chars:
                raise PdfValidationError(
                    "scanned_pdf",
                    "No usable text layer was found — this looks like a scanned or "
                    "image-only PDF. OCR is not supported yet, so text-based PDFs only.",
                )
            return ExtractionResult(
                pages=pages, total_pdf_pages=doc.page_count, text_chars=total_chars
            )
        finally:
            doc.close()

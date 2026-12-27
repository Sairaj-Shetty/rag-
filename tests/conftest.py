"""Shared fixtures: test settings, API client, synthetic PDF factory.

Tests use the deterministic "hash" embedding backend so the whole pipeline can
be verified offline (CI has no access to model downloads). Real-model tests
live in test_local_model.py and auto-skip when weights are unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

# A small 3-page "employee handbook + mini report" used across tests.
# Deliberately spans different document categories from the project brief.
DEFAULT_PAGES = [
    # page 1 — leave policy
    "DocuMind Employee Handbook.\n\nLeave Policy. Employees get 21 days of paid "
    "annual leave every year. Unused leave up to 5 days may be carried forward "
    "to the next year.",
    # page 2 — work-from-home policy
    "Work From Home Policy. Employees may work from home up to two days per week "
    "with manager approval. Working remotely from another country is not allowed.",
    # page 3 — mini company report
    "Company Report 2025.\n\nRevenue was 10.5 million dollars in 2025, an increase "
    "of 12 percent over the previous year. The main business segments are cloud "
    "services and hardware.",
]


def make_pages_report() -> list[str]:
    """A second synthetic document used by isolation and evaluation tests."""
    return [
        "Quarterly Report Q4.\n\nThe quarterly revenue reached 4.2 million dollars. "
        "Growth came mainly from the cloud services segment this quarter.",
        "Risks. The report mentions supply chain delays and currency fluctuation "
        "as the main risks for the next year.",
    ]


def make_test_settings(tmp_path: Path, **overrides) -> Settings:
    """Fast, isolated settings: hash embeddings, extractive LLM, no sweeper."""
    base = dict(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        embedding_backend="hash",
        embedding_dim=1024,  # wide hash space keeps false similarity negligible
        chunk_size=400,
        chunk_overlap=60,
        min_chunk_chars=25,
        llm_backend="extractive",  # deterministic offline stand-in for the LLM
        retrieve_with_history=False,  # eval-validated default (see README)
        session_ttl_minutes=0,
        cleanup_orphans_on_startup=False,
        sweeper_interval_seconds=1,
    )
    base.update(overrides)
    return Settings(**base, _env_file=None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_test_settings(tmp_path)


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def make_pdf(tmp_path: Path):
    """Factory: build small synthetic PDFs for tests.

    pages: list of strings (one per page). Pass "" or None for a blank page
    (simulates a scanned/image-only page).
    encrypt: password -> produce an encrypted PDF.
    """

    def _make(
        name: str = "sample.pdf",
        pages: list[str] | None = None,
        encrypt: str | None = None,
    ) -> Path:
        page_texts = pages if pages is not None else DEFAULT_PAGES
        doc = pymupdf.open()
        for text in page_texts:
            page = doc.new_page()
            if text:
                rect = pymupdf.Rect(50, 50, 545, 750)
                page.insert_textbox(rect, text, fontsize=11)
        out_path = tmp_path / name
        if encrypt:
            doc.save(
                out_path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=encrypt,
                user_pw=encrypt,
            )
        else:
            doc.save(out_path)
        doc.close()
        return out_path

    return _make


@pytest.fixture
def upload_pdf(client, make_pdf):
    """Factory: create a synthetic PDF and upload it through the API."""

    def _upload(name: str = "sample.pdf", pages: list[str] | None = None):
        pdf_path = make_pdf(name=name, pages=pages)
        with open(pdf_path, "rb") as handle:
            return client.post(
                "/api/documents",
                files={"file": (pdf_path.name, handle.read(), "application/pdf")},
            )

    return _upload

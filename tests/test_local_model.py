"""Integration tests with the REAL local embedding model (all-MiniLM-L6-v2).

These tests auto-skip when the model weights are not available locally
(models/all-MiniLM-L6-v2) and sentence-transformers cannot download them.
On a normal development machine with internet access they run automatically
after the first `pip install` pulls the model from the Hugging Face Hub.

They cover what the hash backend cannot: semantic (paraphrase, typo-tolerant)
matching — the actual retrieval quality users will experience.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.services.embeddings import EmbeddingError, EmbeddingService

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "all-MiniLM-L6-v2"

pytestmark = pytest.mark.local_model


def real_model_available() -> bool:
    if MODEL_DIR.exists():
        return True
    # No local copy: try whether sentence-transformers can load from the Hub.
    try:
        settings = Settings(embedding_backend="sentence_transformers", _env_file=None)
        EmbeddingService(settings).encode(["probe"])
        return True
    except EmbeddingError:
        return False


@pytest.fixture(scope="module")
def real_service():
    if not real_model_available():
        pytest.skip("Local MiniLM weights unavailable and Hub download not possible here.")
    settings = Settings(
        embedding_backend="sentence_transformers",
        embedding_model_path=MODEL_DIR if MODEL_DIR.exists() else None,
        embedding_device="cpu",
        _env_file=None,
    )
    return EmbeddingService(settings)


def test_real_model_dimension_is_384(real_service):
    vectors = real_service.encode(["hello world"])
    assert vectors.shape == (1, 384)


def test_paraphrased_questions_match_semantically(real_service):
    docs = real_service.encode(
        [
            "Employees get 21 days of paid annual leave every year.",
            "Revenue was 10.5 million dollars in 2025.",
        ]
    )
    paraphrase = real_service.encode_query("What is the yearly paid vacation allowance?")
    unrelated = real_service.encode_query("capital city of France cuisine")

    doc_leave = docs[0]
    assert float(doc_leave @ paraphrase) > float(doc_leave @ unrelated)


def test_misspelled_query_still_finds_the_right_topic(real_service):
    docs = real_service.encode(
        [
            "Employees get 21 days of paid annual leave every year.",
            "Revenue was 10.5 million dollars in 2025.",
        ]
    )
    typo_query = real_service.encode_query("how many anual leaves are alowed?")  # deliberate typos
    assert float(docs[0] @ typo_query) > float(docs[1] @ typo_query)


def test_end_to_end_retrieval_with_real_model(tmp_path):
    """Upload -> index -> retrieve through the full API with the real model."""
    if not real_model_available():
        pytest.skip("Local MiniLM weights unavailable and Hub download not possible here.")
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import DEFAULT_PAGES

    settings = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        embedding_backend="sentence_transformers",
        embedding_model_path=MODEL_DIR if MODEL_DIR.exists() else None,
        embedding_device="cpu",
        chunk_size=400,
        chunk_overlap=60,
        min_chunk_chars=25,
        session_ttl_minutes=0,
        cleanup_orphans_on_startup=False,
        _env_file=None,
    )
    with TestClient(create_app(settings)) as client:
        import pymupdf

        doc = pymupdf.open()
        for text in DEFAULT_PAGES:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), text, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        upload = client.post(
            "/api/documents", files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")}
        )
        assert upload.status_code == 201
        session_id = upload.json()["session"]["session_id"]

        # A paraphrased question (not literally present in the document).
        search = client.post(
            f"/api/documents/{session_id}/search",
            json={"query": "How many annual leaves are allowed?", "top_k": 2},
        )
        assert search.status_code == 200
        results = search.json()["results"]
        assert results, "retrieval returned nothing"
        assert results[0]["page_number"] == 1
        # Measured with all-MiniLM-L6-v2 on CPU: a short paraphrased question vs
        # its chunk lands around 0.22-0.30 cosine. Calibrated in Phase 2 evaluation.
        assert results[0]["similarity"] > 0.20

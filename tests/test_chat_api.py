"""API tests for the chat endpoints (hash embeddings + extractive LLM)."""

from tests.conftest import DEFAULT_PAGES, make_test_settings


def _upload(client, name="handbook.pdf", pages=None):
    return client.post(
        "/api/documents",
        files={"file": (name, _pdf_bytes(pages or DEFAULT_PAGES), "application/pdf")},
    )


def _pdf_bytes(pages):
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_chat_answers_with_page_citations(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]

    response = client.post(
        f"/api/documents/{session_id}/chat",
        json={"question": "How many annual leaves are allowed?"},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "answer"
    assert "21 days" in body["answer"]           # grounded in the document
    assert 1 in body["cited_pages"]              # leaves live on page 1
    assert body["sources"], "sources must list retrieved chunks"
    assert body["sources"][0]["page_number"] == 1
    assert body["max_similarity"] >= body["min_similarity_threshold"]
    assert body["turn_index"] == 1


def test_chat_refuses_when_information_is_not_in_the_document(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]

    response = client.post(
        f"/api/documents/{session_id}/chat",
        json={"question": "capital of France Paris cuisine restaurants"},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "no_evidence"
    assert body["answer"] == "This information is not in the document."
    assert body["cited_pages"] == []
    assert body["max_similarity"] < body["min_similarity_threshold"]


def test_chat_history_accumulates_and_can_be_cleared(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]

    first = client.post(
        f"/api/documents/{session_id}/chat", json={"question": "How many annual leaves are allowed?"}
    ).json()
    second = client.post(
        f"/api/documents/{session_id}/chat", json={"question": "What is the work from home policy?"}
    ).json()
    assert (first["turn_index"], second["turn_index"]) == (1, 2)

    history = client.get(f"/api/documents/{session_id}/chat").json()
    assert len(history["turns"]) == 2
    assert history["turns"][0]["question"] == "How many annual leaves are allowed?"
    assert history["turns"][1]["pages"] == [2]

    cleared = client.delete(f"/api/documents/{session_id}/chat").json()
    assert cleared["cleared_turns"] == 2
    assert client.get(f"/api/documents/{session_id}/chat").json()["turns"] == []

    # Document still works after clearing the conversation.
    again = client.post(
        f"/api/documents/{session_id}/chat", json={"question": "How many annual leaves are allowed?"}
    )
    assert again.status_code == 200 and again.json()["turn_index"] == 1


def test_follow_up_question_works_with_expansion_enabled(settings, tmp_path, make_pdf):
    """With query expansion enabled, terse follow-ups still find their topic."""
    from app.main import create_app
    from fastapi.testclient import TestClient

    expansion_settings = make_test_settings(tmp_path, retrieve_with_history=True)
    with TestClient(create_app(expansion_settings)) as client:
        pdf_path = make_pdf()
        with open(pdf_path, "rb") as handle:
            upload = client.post(
                "/api/documents",
                files={"file": (pdf_path.name, handle.read(), "application/pdf")},
            )
        session_id = upload.json()["session"]["session_id"]

        client.post(
            f"/api/documents/{session_id}/chat",
            json={"question": "How many annual leaves are allowed?"},
        )
        # Deliberately terse follow-up.
        response = client.post(
            f"/api/documents/{session_id}/chat", json={"question": "carry forward?"}
        )
        assert response.status_code == 200
        body = response.json()

        assert body["status"] == "answer"
        assert body["turn_index"] == 2
        assert body["cited_pages"] == [1]  # carry-forward rule lives on page 1


def test_follow_up_question_works_without_expansion(client, upload_pdf):
    """Default behaviour (expansion off, eval-validated): a self-contained
    follow-up question retrieves its topic and keeps the conversation going."""
    session_id = upload_pdf().json()["session"]["session_id"]

    first = client.post(
        f"/api/documents/{session_id}/chat",
        json={"question": "How many annual leaves are allowed?"},
    ).json()
    assert first["turn_index"] == 1

    second = client.post(
        f"/api/documents/{session_id}/chat",
        json={"question": "Can employees carry unused leave forward?"},
    ).json()

    assert second["status"] == "answer"
    assert second["turn_index"] == 2
    assert second["cited_pages"] == [1]  # carry-forward rule lives on page 1


def test_chat_on_unknown_session_returns_404(client):
    response = client.post("/api/documents/" + "9" * 32 + "/chat", json={"question": "hi"})
    assert response.status_code == 404


def test_chat_validates_the_question(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]
    assert client.post(f"/api/documents/{session_id}/chat", json={"question": ""}).status_code == 422
    assert client.post(f"/api/documents/{session_id}/chat", json={"question": "x" * 2001}).status_code == 422


def test_history_on_unknown_session_returns_404(client):
    assert client.get("/api/documents/" + "9" * 32 + "/chat").status_code == 404
    assert client.delete("/api/documents/" + "9" * 32 + "/chat").status_code == 404


def test_chat_is_isolated_between_sessions(client, upload_pdf):
    from tests.conftest import make_pages_report

    policy_session = upload_pdf(name="policy.pdf").json()["session"]["session_id"]
    report_session = upload_pdf(name="report.pdf", pages=make_pages_report()).json()["session"]["session_id"]

    # Supply-chain risks appear ONLY in the report document, never in the handbook.
    policy_answer = client.post(
        f"/api/documents/{policy_session}/chat",
        json={"question": "What does the document say about supply chain risks?"},
    ).json()
    assert policy_answer["status"] == "no_evidence"

    # ...but the report session answers the same question from its own document.
    report_answer = client.post(
        f"/api/documents/{report_session}/chat",
        json={"question": "What does the document say about supply chain risks?"},
    ).json()
    assert report_answer["status"] == "answer"
    assert "supply chain" in report_answer["answer"].lower()
    assert 2 in report_answer["cited_pages"]


def test_health_reports_llm_backend(client):
    body = client.get("/api/health").json()
    assert body["llm_backend"] == "extractive"
    assert body["llm_ready"] is True


def test_real_embedding_model_matches_real_paraphrase(tmp_path):
    """Integration: real MiniLM + real chat flow (extractive answer backend).

    Runs on machines with the embedding model available (auto-skipped when
    weights are unavailable or sentence-transformers is not installed).
    """
    import pytest

    from pathlib import Path

    model_dir = Path(__file__).resolve().parent.parent / "models" / "all-MiniLM-L6-v2"
    if not model_dir.exists():
        pytest.skip("MiniLM weights unavailable in this sandbox.")
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pytest.skip("sentence-transformers not installed.")

    from app.config import Settings
    from app.main import create_app
    from fastapi.testclient import TestClient

    settings = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        embedding_backend="sentence_transformers",
        embedding_model_path=model_dir,
        embedding_device="cpu",
        chunk_size=400,
        chunk_overlap=60,
        min_chunk_chars=25,
        llm_backend="extractive",
        session_ttl_minutes=0,
        cleanup_orphans_on_startup=False,
        _env_file=None,
    )
    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/documents", files={"file": ("handbook.pdf", _pdf_bytes(DEFAULT_PAGES), "application/pdf")}
        )
        session_id = upload.json()["session"]["session_id"]

        chat = client.post(
            f"/api/documents/{session_id}/chat",
            json={"question": "How many annual leaves are allowed?"},
        )
        body = chat.json()
        assert body["status"] == "answer"
        assert body["cited_pages"] == [1]
        assert "21 days" in body["answer"]

        refused = client.post(
            f"/api/documents/{session_id}/chat",
            json={"question": "capital of France Paris cuisine restaurants"},
        ).json()
        assert refused["status"] == "no_evidence"

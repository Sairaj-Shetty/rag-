"""API endpoint tests: health, upload, status, search, delete, error handling."""

from tests.conftest import make_test_settings


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "DocuMind AI"
    assert body["embedding_backend"] == "hash"
    assert body["active_sessions"] == 0


def test_upload_success_reports_pages_and_chunks(client, make_pdf):
    pdf_path = make_pdf()
    with open(pdf_path, "rb") as handle:
        response = client.post(
            "/api/documents", files={"file": ("handbook.pdf", handle.read(), "application/pdf")}
        )

    assert response.status_code == 201
    session = response.json()["session"]
    assert session["status"] == "ready"
    assert session["filename"] == "handbook.pdf"
    assert session["page_count"] == 3
    assert session["chunk_count"] >= 3  # at least one chunk per page
    assert len(session["session_id"]) == 32


def test_document_status_endpoint(client, upload_pdf):
    response = upload_pdf()
    session_id = response.json()["session"]["session_id"]

    status = client.get(f"/api/documents/{session_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "ready"


def test_search_returns_page_citations_sorted_by_similarity(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]

    response = client.post(
        f"/api/documents/{session_id}/search",
        json={"query": "annual leave 21 days paid every year", "top_k": 3},
    )
    assert response.status_code == 200
    body = response.json()

    assert len(body["results"]) == 3
    assert body["results"][0]["page_number"] == 1
    assert "annual leave" in body["results"][0]["text"].lower()
    similarities = [r["similarity"] for r in body["results"]]
    assert similarities == sorted(similarities, reverse=True)
    assert body["max_similarity"] == similarities[0]


def test_search_top_k_is_respected(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]
    response = client.post(
        f"/api/documents/{session_id}/search", json={"query": "revenue report", "top_k": 1}
    )
    assert len(response.json()["results"]) == 1


def test_unanswerable_query_scores_lower_than_answerable_one(client, upload_pdf):
    """Plumbing for the Phase 2 'not in the document' answer: weak evidence scores low."""
    session_id = upload_pdf().json()["session"]["session_id"]

    answerable = client.post(
        f"/api/documents/{session_id}/search", json={"query": "annual leave 21 days"}
    ).json()["max_similarity"]
    unanswerable = client.post(
        f"/api/documents/{session_id}/search", json={"query": "capital of France Paris cuisine"}
    ).json()["max_similarity"]

    assert unanswerable < answerable
    assert unanswerable < 0.2  # below the configured min_similarity threshold


def test_invalid_upload_rejected_with_clear_code(client):
    response = client.post(
        "/api/documents", files={"file": ("notes.txt", b"plain text file", "text/plain")}
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "not_a_pdf"


def test_encrypted_upload_rejected(client, make_pdf):
    pdf_path = make_pdf(encrypt="secret")
    with open(pdf_path, "rb") as handle:
        response = client.post(
            "/api/documents", files={"file": ("locked.pdf", handle.read(), "application/pdf")}
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "encrypted"


def test_scanned_pdf_rejected(client, make_pdf):
    pdf_path = make_pdf(pages=["", ""])
    with open(pdf_path, "rb") as handle:
        response = client.post(
            "/api/documents", files={"file": ("scan.pdf", handle.read(), "application/pdf")}
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "scanned_pdf"


def test_oversized_upload_rejected(settings, tmp_path):
    fastapi_client_settings = make_test_settings(tmp_path, max_upload_mb=0)
    from app.main import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(fastapi_client_settings)) as client:
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), "Tiny document.")
        data = doc.tobytes()
        doc.close()

        response = client.post(
            "/api/documents", files={"file": ("small.pdf", data, "application/pdf")}
        )
        assert response.status_code == 400
        assert "limit" in response.json()["detail"].lower()


def test_delete_document_then_all_endpoints_return_404(client, upload_pdf):
    session_id = upload_pdf().json()["session"]["session_id"]

    assert client.delete(f"/api/documents/{session_id}").status_code == 200
    assert client.get(f"/api/documents/{session_id}").status_code == 404
    assert client.post(
        f"/api/documents/{session_id}/search", json={"query": "leave"}
    ).status_code == 404
    assert client.delete(f"/api/documents/{session_id}").status_code == 404


def test_unknown_session_returns_404(client):
    assert client.get("/api/documents/" + "9" * 32).status_code == 404


def test_malformed_session_id_rejected(client):
    assert client.get("/api/documents/not-a-session-id").status_code == 400


def test_startup_cleanup_removes_orphan_collections(settings):
    """Sessions are in-memory; a restart must wipe leftover vector collections."""
    from app.main import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings)) as first_client:
        first_client.post("/api/documents", files={"file": ("a.pdf", _tiny_pdf(), "application/pdf")})
        assert first_client.app.state.vectors.count_collections() == 1

    settings.cleanup_orphans_on_startup = True
    with TestClient(create_app(settings)) as second_client:
        assert second_client.app.state.vectors.count_collections() == 0


def _tiny_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 545, 750),
        "Tiny policy text for the orphan cleanup test. " * 5,
    )
    data = doc.tobytes()
    doc.close()
    return data

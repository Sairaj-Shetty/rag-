"""Session isolation: different users must never see each other's documents."""

from tests.conftest import DEFAULT_PAGES, make_test_settings

POLICY_PAGES = DEFAULT_PAGES[:2]  # handbook pages
REPORT_PAGES = [
    "Quarterly Report Q4.\n\nThe quarterly revenue reached 4.2 million dollars. "
    "Growth came mainly from the cloud services segment.",
    "Risks. The report mentions supply chain delays and currency fluctuation risks.",
]


def test_two_sessions_return_only_their_own_content(client, upload_pdf):
    policy_session = upload_pdf(name="policy.pdf", pages=POLICY_PAGES).json()["session"]["session_id"]
    report_session = upload_pdf(name="report.pdf", pages=REPORT_PAGES).json()["session"]["session_id"]
    assert policy_session != report_session

    # A report-specific query inside the policy session finds nothing about revenue.
    policy_results = client.post(
        f"/api/documents/{policy_session}/search",
        json={"query": "quarterly revenue 4.2 million dollars cloud segment", "top_k": 5},
    ).json()
    assert all("4.2 million" not in r["text"] for r in policy_results["results"])

    # The same query inside the report session hits the report chunk directly.
    report_results = client.post(
        f"/api/documents/{report_session}/search",
        json={"query": "quarterly revenue 4.2 million dollars cloud segment", "top_k": 1},
    ).json()
    assert "4.2 million" in report_results["results"][0]["text"]
    assert report_results["results"][0]["page_number"] == 1


def test_deleting_one_session_keeps_the_other_working(client, upload_pdf):
    policy_session = upload_pdf(name="policy.pdf", pages=POLICY_PAGES).json()["session"]["session_id"]
    report_session = upload_pdf(name="report.pdf", pages=REPORT_PAGES).json()["session"]["session_id"]

    assert client.delete(f"/api/documents/{policy_session}").status_code == 200

    response = client.post(
        f"/api/documents/{report_session}/search",
        json={"query": "supply chain delays risks", "top_k": 1},
    )
    assert response.status_code == 200
    assert "supply chain" in response.json()["results"][0]["text"].lower()


def test_uploaded_documents_never_share_a_vector_collection(client, upload_pdf):
    upload_pdf(name="policy.pdf", pages=POLICY_PAGES)
    upload_pdf(name="report.pdf", pages=REPORT_PAGES)

    collections = client.app.state.vectors.count_collections()
    assert collections == 2  # one isolated collection per session


def test_isolated_settings_give_fresh_stores(tmp_path):
    """Two apps with different data dirs never share vector data."""
    from app.main import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(make_test_settings(tmp_path / "one"))) as first, TestClient(
        create_app(make_test_settings(tmp_path / "two"))
    ) as second:
        assert first.app.state.settings.chroma_dir != second.app.state.settings.chroma_dir

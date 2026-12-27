"""DocuMind AI — Streamlit front-end (Phase 1).

Phase 1 demonstrates the ingestion + retrieval pipeline end to end:
upload a PDF, watch processing status, and preview which chunks (with page
numbers) semantic search returns for a question.

Phase 2 will replace this preview with real LLM-generated chat answers.
Everything talks to the FastAPI backend over REST — the UI holds no AI logic.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_URL = os.environ.get("DOCUMIND_BACKEND_URL", "http://localhost:8000")
API = f"{BACKEND_URL}/api"
UPLOAD_TIMEOUT = 600  # seconds; large PDFs take a while on CPU


st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="centered")
st.title("📄 DocuMind AI")
st.caption(
    "Chat with any PDF using fully local, open-source AI — no external AI APIs. "
    "**Phase 1:** upload a document and preview semantic retrieval with source page numbers. "
    "LLM chat answers arrive in Phase 2."
)


def check_backend() -> dict | None:
    try:
        response = requests.get(f"{API}/health", timeout=5)
        if response.ok:
            return response.json()
    except requests.RequestException:
        pass
    return None


def reset_session() -> None:
    st.session_state.session = None
    st.session_state.uploaded_key = None


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("Backend")
    health = check_backend()
    if health:
        st.success(f"Connected · v{health['app_version']}")
        st.text(f"Embeddings: {health['embedding_backend']}")
        st.text(f"Model: {health['embedding_model']}")
    else:
        st.error("Backend unreachable.\n\nStart it with:\n`uvicorn app.main:app --reload`")

    st.subheader("Document")
    session = st.session_state.get("session")
    if session:
        st.text(f"File: {session['filename']}")
        st.text(f"Pages: {session['page_count']}")
        st.text(f"Chunks: {session['chunk_count']}")
        st.text(f"Session: {session['session_id'][:8]}…")
        if st.button("🗑️ Replace document", use_container_width=True):
            try:
                requests.delete(f"{API}/documents/{session['session_id']}", timeout=30)
            except requests.RequestException:
                pass  # backend down — still clear the local session
            st.session_state["pdf_uploader"] = None
            reset_session()
            st.rerun()
    else:
        st.info("No document uploaded yet.")

# ------------------------------------------------------------------ upload
uploaded = st.file_uploader(
    "Upload a PDF document", type=["pdf"], key="pdf_uploader", accept_multiple_files=False
)
uploaded_key = f"{uploaded.name}:{uploaded.size}" if uploaded else None

if uploaded and uploaded_key != st.session_state.get("uploaded_key"):
    with st.spinner("Processing document: extracting text, chunking, embedding…"):
        try:
            response = requests.post(
                f"{API}/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=UPLOAD_TIMEOUT,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")
            response = None

    if response is not None:
        if response.ok:
            st.session_state.session = response.json()["session"]
            st.session_state.uploaded_key = uploaded_key
            st.rerun()
        else:
            detail = response.json().get("detail", response.text)
            message = detail.get("message", str(detail)) if isinstance(detail, dict) else str(detail)
            st.error(f"Upload failed: {message}")

session = st.session_state.get("session")

# ------------------------------------------------- retrieval preview (Phase 1)
if session and session.get("status") == "ready":
    st.success(f"✅ **{session['filename']}** processed — {session['page_count']} pages indexed into {session['chunk_count']} chunks.")
    st.divider()
    st.subheader("🔎 Retrieval preview")
    st.caption(
        "Type a question and see exactly which document chunks (with page numbers) the "
        "semantic search retrieves. In Phase 2 these chunks are given to a local LLM to "
        "generate the final chat answer."
    )
    query = st.text_input(
        "Your question",
        placeholder="e.g. How many annual leaves are allowed per year?",
        key="query_input",
    )
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 10, value=4)

    if st.button("Search document", type="primary", disabled=not query.strip()):
        try:
            response = requests.post(
                f"{API}/documents/{session['session_id']}/search",
                json={"query": query.strip(), "top_k": top_k},
                timeout=120,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")
            response = None

        if response is not None and response.ok:
            data = response.json()
            if not data["results"]:
                st.warning("Nothing retrieved from the document for this question.")
            elif data["max_similarity"] < data["min_similarity_threshold"]:
                st.warning(
                    "Best match is weak — the document may not contain this information. "
                    "(Phase 2 will make the chatbot say this politely instead of guessing.)"
                )
            for rank, chunk in enumerate(data["results"], start=1):
                similarity_pct = chunk["similarity"] * 100
                st.markdown(
                    f"**{rank}. Page {chunk['page_number']}** · "
                    f"similarity `{similarity_pct:.1f}%` · chunk `{chunk['chunk_id']}`"
                )
                st.progress(min(chunk["similarity"], 1.0))
                st.text(chunk["text"][:600] + ("…" if len(chunk["text"]) > 600 else ""))
                st.divider()
elif session and session.get("status") == "failed":
    st.error(f"Processing failed: {session.get('error')}")
else:
    st.info("👈 Upload a text-based PDF to get started. Scanned/image-only PDFs are detected and rejected (OCR is a future feature).")

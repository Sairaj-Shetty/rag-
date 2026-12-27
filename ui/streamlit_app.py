"""DocuMind AI — Streamlit chatbot front-end (Phase 2).

A minimal chat interface: upload a PDF, ask questions, get grounded answers
with source page citations. All AI logic lives in the FastAPI backend — the
UI only calls REST endpoints and renders the conversation.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_URL = os.environ.get("DOCUMIND_BACKEND_URL", "http://localhost:8000")
API = f"{BACKEND_URL}/api"
UPLOAD_TIMEOUT = 600   # seconds; large PDFs take a while on CPU
CHAT_TIMEOUT = 600     # seconds; first LLM answer includes model load time


st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="centered")
st.title("📄 DocuMind AI")
st.caption(
    "Chat with any PDF using fully local, open-source AI — no external AI APIs. "
    "Answers cite the exact source pages."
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
    st.session_state.messages = []
    st.session_state.uploaded_key = None


def extract_detail(response: requests.Response) -> str:
    detail = response.json().get("detail", response.text)
    if isinstance(detail, dict):
        return str(detail.get("message", detail))
    return str(detail)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("Backend")
    health = check_backend()
    if health:
        st.success(f"Connected · v{health['app_version']}")
        st.text(f"Embeddings: {health['embedding_model'].split('/')[-1]}")
        if health.get("llm_backend") == "llama_cpp":
            if health.get("llm_ready"):
                st.success("LLM: local model loaded ✔")
            else:
                st.warning("LLM: model file missing — set LLM_MODEL_PATH")
        else:
            st.info(f"LLM: {health['llm_backend']} (non-neural test mode)")
    else:
        st.error("Backend unreachable.\n\nStart it with:\n`uvicorn app.main:app --reload`")

    st.subheader("Document")
    session = st.session_state.get("session")
    if session:
        st.text(f"File: {session['filename']}")
        st.text(f"Pages: {session['page_count']}")
        st.text(f"Chunks: {session['chunk_count']}")
        col_clear, col_replace = st.columns(2)
        if col_clear.button("🧹 Clear chat", use_container_width=True):
            try:
                requests.delete(f"{API}/documents/{session['session_id']}/chat", timeout=30)
            except requests.RequestException:
                pass
            st.session_state.messages = []
            st.rerun()
        if col_replace.button("🔄 New PDF", use_container_width=True):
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
            st.session_state.messages = []
            st.rerun()
        else:
            st.error(f"Upload failed: {extract_detail(response)}")

session = st.session_state.get("session")

# ------------------------------------------------------------------ chat
if session and session.get("status") == "ready":
    st.success(
        f"✅ **{session['filename']}** ready — {session['page_count']} pages indexed. "
        "Ask anything about the document."
    )

    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("pages"):
                    chips = " ".join(f"`Page {p}`" for p in message["pages"])
                    st.markdown(f"📖 Sources: {chips}")
                if message.get("status") == "no_evidence":
                    st.caption("No matching content was found in this document.")
                if message.get("sources"):
                    with st.expander("Show retrieved evidence"):
                        for source in message["sources"]:
                            st.markdown(
                                f"**Page {source['page_number']}** · similarity "
                                f"`{source['similarity'] * 100:.1f}%`"
                            )
                            st.text(source["text"][:400])
                            st.divider()

    question = st.chat_input("Ask a question about the document…")
    if question and question.strip():
        st.session_state.messages.append({"role": "user", "content": question.strip()})
        with st.chat_message("user"):
            st.markdown(question.strip())
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    response = requests.post(
                        f"{API}/documents/{session['session_id']}/chat",
                        json={"question": question.strip()},
                        timeout=CHAT_TIMEOUT,
                    )
                except requests.RequestException as exc:
                    st.error(f"Could not reach the backend: {exc}")
                    response = None

            if response is not None and response.ok:
                data = response.json()
                if data["status"] == "no_evidence":
                    shown = (
                        f"🤷 {data['answer']}\n\n"
                        "_I only answer from the uploaded document — try rephrasing, "
                        "or ask about something the PDF covers._"
                    )
                else:
                    shown = data["answer"]
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": shown,
                        "pages": data["cited_pages"],
                        "status": data["status"],
                        "sources": data["sources"],
                    }
                )
                st.rerun()
            elif response is not None:
                st.error(f"Chat failed: {extract_detail(response)}")
elif session and session.get("status") == "failed":
    st.error(f"Processing failed: {session.get('error')}")
else:
    st.info(
        "👈 Upload a text-based PDF to start chatting. Scanned/image-only PDFs are "
        "detected and rejected (OCR is a future feature)."
    )
    st.markdown(
        "**Example questions once a document is uploaded:**\n"
        "- *Explain the main topic of this document in simple words.*\n"
        "- *How many annual leaves are allowed?*\n"
        "- *Summarize the key points for revision.*"
    )

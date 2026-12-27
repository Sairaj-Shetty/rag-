"""Document endpoints: upload + processing, status, semantic search, removal.

All endpoints are sync (``def``), so FastAPI runs them in its threadpool and a
slow CPU-bound ingest never blocks the event loop.
"""

from __future__ import annotations

import re

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas import (
    DeleteResponse,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
    SessionInfo,
    UploadResponse,
)
from app.services.embeddings import EmbeddingError
from app.services.ingest import SessionNotFoundError
from app.services.pdf_processor import PdfValidationError
from app.services.vector_store import VectorStoreError

router = APIRouter(prefix="/documents", tags=["documents"])

# Session ids are 32-char hex (uuid4().hex) — validated to keep collection names safe.
_SESSION_ID = re.compile(r"^[0-9a-f]{32}$")


def _check_session_id(session_id: str) -> str:
    if not _SESSION_ID.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session id format.")
    return session_id


@router.post("", response_model=UploadResponse, status_code=201)
def upload_document(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Upload a PDF, run the full ingestion pipeline, return the session info."""
    settings = request.app.state.settings
    filename = file.filename or "document.pdf"
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        record = request.app.state.ingest.ingest(filename, data)
    except PdfValidationError as exc:
        raise HTTPException(
            status_code=400, detail={"code": exc.code, "message": exc.message}
        ) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return UploadResponse(
        message="Document processed and indexed successfully.",
        session=SessionInfo(
            session_id=record.session_id,
            filename=record.filename,
            status=record.status,
            page_count=record.page_count,
            chunk_count=record.chunk_count,
            error=record.error,
            created_at=record.created_at,
        ),
    )


@router.get("/{session_id}", response_model=SessionInfo)
def get_document_status(request: Request, session_id: str) -> SessionInfo:
    """Processing status and stats of one uploaded document."""
    _check_session_id(session_id)
    record = request.app.state.sessions.get(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return SessionInfo(
        session_id=record.session_id,
        filename=record.filename,
        status=record.status,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        error=record.error,
        created_at=record.created_at,
    )


@router.post("/{session_id}/search", response_model=SearchResponse)
def semantic_search(request: Request, session_id: str, body: SearchRequest) -> SearchResponse:
    """Phase 1 retrieval preview: which chunks/pages match the question best.

    In Phase 2 the /chat endpoint will feed these chunks to the local LLM.
    """
    _check_session_id(session_id)
    settings = request.app.state.settings
    try:
        results = request.app.state.ingest.search(session_id, body.query, body.top_k)
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.") from None
    except EmbeddingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc

    max_similarity = max((r["similarity"] for r in results), default=0.0)
    return SearchResponse(
        session_id=session_id,
        query=body.query,
        results=[RetrievedChunk(**r) for r in results],
        max_similarity=max_similarity,
        min_similarity_threshold=settings.min_similarity,
    )


@router.delete("/{session_id}", response_model=DeleteResponse)
def delete_document(request: Request, session_id: str) -> DeleteResponse:
    """Remove the document: drop its vector collection and session record."""
    _check_session_id(session_id)
    try:
        request.app.state.ingest.remove(session_id)
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.") from None
    return DeleteResponse(deleted=True, session_id=session_id)

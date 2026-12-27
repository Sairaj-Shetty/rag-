"""Ingestion orchestrator: validate -> extract -> clean -> chunk -> embed -> index.

This is the Phase 1 heart of the RAG pipeline. Each step lives in its own
service so the flow is easy to explain step by step in an interview:

    upload -> PdfProcessor -> Chunker -> EmbeddingService -> VectorStore
           -> (Phase 2) retrieve -> local LLM -> cited answer
"""

from __future__ import annotations

import uuid

import numpy as np

from app.config import Settings
from app.services.chunker import Chunker
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.pdf_processor import PdfProcessor, PdfValidationError
from app.services.session_store import SessionRecord, SessionStore
from app.services.vector_store import VectorStore


class SessionNotFoundError(KeyError):
    """Raised when a session id does not exist (maps to HTTP 404)."""


class IngestService:
    """Coordinates all services for document upload, search and removal."""

    def __init__(
        self,
        settings: Settings,
        pdf_processor: PdfProcessor,
        chunker: Chunker,
        embeddings: EmbeddingService,
        vector_store: VectorStore,
        sessions: SessionStore,
    ) -> None:
        self._settings = settings
        self._pdf = pdf_processor
        self._chunker = chunker
        self._embeddings = embeddings
        self._vectors = vector_store
        self._sessions = sessions

    # ---------------------------------------------------------------- upload
    def ingest(self, filename: str, data: bytes) -> SessionRecord:
        """Run the full pipeline for one uploaded PDF and return its session."""
        session_id = uuid.uuid4().hex
        record = self._sessions.create(session_id, filename)
        try:
            self._pdf.validate(filename, data)
            extraction = self._pdf.extract_pages(data)
            chunks = self._chunker.chunk_pages(extraction.pages)
            if not chunks:
                raise PdfValidationError(
                    "no_text",
                    "No usable text could be extracted from this PDF.",
                )
            vectors = self._embeddings.encode([chunk.text for chunk in chunks])
            collection = self._vectors.create_session_collection(session_id)
            self._vectors.add_chunks(collection, chunks, vectors)
            self._sessions.mark_ready(
                session_id,
                page_count=extraction.total_pdf_pages,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            # Never leave a half-built session behind.
            error = getattr(exc, "message", None) or str(exc)
            self._sessions.mark_failed(session_id, error)
            self._vectors.delete_session(session_id)
            raise
        return self._sessions.get(session_id)  # type: ignore[return-value]

    # ---------------------------------------------------------------- search
    def search(self, session_id: str, query: str, top_k: int | None) -> list[dict]:
        """Retrieve the most relevant chunks (with page numbers) for a question."""
        record = self._sessions.get(session_id)
        if record is None:
            raise SessionNotFoundError(session_id)
        if record.status != "ready":
            raise EmbeddingError(
                f"Document for session '{session_id}' is not ready (status: {record.status})."
            )

        query_embedding: np.ndarray = self._embeddings.encode_query(query)
        effective_top_k = top_k or self._settings.top_k
        return self._vectors.query(session_id, query_embedding, effective_top_k)

    # ---------------------------------------------------------------- delete
    def remove(self, session_id: str) -> bool:
        """Delete the session's vectors and its record. Returns True if it existed."""
        record = self._sessions.get(session_id)
        if record is None:
            raise SessionNotFoundError(session_id)
        self._vectors.delete_session(session_id)
        return self._sessions.delete(session_id)

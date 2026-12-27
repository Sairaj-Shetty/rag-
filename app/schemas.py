"""Pydantic request/response models for the DocuMind AI API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    embedding_backend: str
    embedding_model: str
    embedding_device: str
    active_sessions: int


class SessionInfo(BaseModel):
    """State of one uploaded document (one chat session)."""

    session_id: str
    filename: str
    status: str  # "processing" | "ready" | "failed"
    page_count: int = 0
    chunk_count: int = 0
    error: str | None = None
    created_at: datetime


class UploadResponse(BaseModel):
    message: str
    session: SessionInfo


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class RetrievedChunk(BaseModel):
    chunk_id: str
    page_number: int
    text: str
    similarity: float


class SearchResponse(BaseModel):
    session_id: str
    query: str
    results: list[RetrievedChunk]
    max_similarity: float
    min_similarity_threshold: float


class DeleteResponse(BaseModel):
    deleted: bool
    session_id: str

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
    llm_backend: str
    llm_ready: bool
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


# --- Chat (Phase 2) -----------------------------------------------------------


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatSource(BaseModel):
    page_number: int
    chunk_id: str
    similarity: float
    text: str


class ChatAnswer(BaseModel):
    session_id: str
    answer: str
    status: str  # "answer" | "no_evidence"
    cited_pages: list[int]
    sources: list[ChatSource]
    max_similarity: float
    min_similarity_threshold: float
    turn_index: int


class ChatTurnOut(BaseModel):
    turn_index: int
    question: str
    answer: str
    status: str
    pages: list[int]
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    session_id: str
    turns: list[ChatTurnOut]


class ClearHistoryResponse(BaseModel):
    session_id: str
    cleared_turns: int

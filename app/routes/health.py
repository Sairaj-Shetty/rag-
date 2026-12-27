"""Health endpoint — also the fastest way to check the backend is reachable."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    embeddings = request.app.state.embeddings
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_version=settings.app_version,
        embedding_backend=embeddings.backend_name,
        embedding_model=embeddings.model_name,
        embedding_device=settings.embedding_device,
        active_sessions=request.app.state.sessions.count_active(),
    )

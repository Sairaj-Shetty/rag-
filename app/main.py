"""FastAPI application factory for DocuMind AI.

Run locally:  uvicorn app.main:app --reload
Interactive API docs: http://localhost:8000/docs
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.routes import chat, documents, health
from app.services.chat import ChatService, PromptBuilder
from app.services.chunker import Chunker
from app.services.embeddings import EmbeddingService
from app.services.ingest import IngestService
from app.services.llm import LLMService
from app.services.pdf_processor import PdfProcessor
from app.services.session_store import SessionStore
from app.services.vector_store import VectorStore


def _run_sweeper(stop_event: threading.Event, settings: Settings, sessions: SessionStore,
                 vectors: VectorStore) -> None:
    """Background loop that deletes expired sessions and their vectors."""
    while not stop_event.wait(settings.sweeper_interval_seconds):
        for session_id in sessions.expired(settings.session_ttl_minutes):
            vectors.delete_session(session_id)
            sessions.delete(session_id)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app with all services wired together (once per process)."""
    settings = settings or get_settings()
    settings.ensure_dirs()

    # --- services (built once; models load lazily on first use) -------------
    sessions = SessionStore()
    vectors = VectorStore(settings)
    embeddings = EmbeddingService(settings)
    ingest = IngestService(
        settings=settings,
        pdf_processor=PdfProcessor(settings),
        chunker=Chunker(settings),
        embeddings=embeddings,
        vector_store=vectors,
        sessions=sessions,
    )
    llm = LLMService(settings)
    chat_service = ChatService(
        settings=settings,
        ingest=ingest,
        llm=llm,
        sessions=sessions,
        prompts=PromptBuilder(settings),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Sessions live in memory; collections from a previous run are orphans.
        if settings.cleanup_orphans_on_startup:
            vectors.wipe_orphan_collections()
        stop_event = threading.Event()
        if settings.session_ttl_minutes > 0:
            sweeper = threading.Thread(
                target=_run_sweeper,
                args=(stop_event, settings, sessions, vectors),
                daemon=True,
                name="session-ttl-sweeper",
            )
            sweeper.start()
        yield
        stop_event.set()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Local RAG chatbot for PDF documents. No external AI APIs.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Streamlit dev front-end talks to this API
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- expose services to routes and tests ---------------------------------
    app.state.settings = settings
    app.state.sessions = sessions
    app.state.vectors = vectors
    app.state.embeddings = embeddings
    app.state.ingest = ingest
    app.state.llm = llm
    app.state.chat = chat_service

    app.include_router(health.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    return app


app = create_app()

"""Chat endpoints: grounded Q&A, conversation history, clear conversation."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import (
    ChatAnswer,
    ChatHistoryResponse,
    ChatRequest,
    ChatTurnOut,
    ClearHistoryResponse,
)
from app.services.chat import ChatError
from app.services.embeddings import EmbeddingError
from app.services.ingest import SessionNotFoundError
from app.services.llm import LLMError
from app.services.vector_store import VectorStoreError

router = APIRouter(tags=["chat"])


@router.post("/documents/{session_id}/chat", response_model=ChatAnswer)
def chat(request: Request, session_id: str, body: ChatRequest) -> ChatAnswer:
    """Answer a question using the uploaded document with local LLM inference.

    Returns the grounded answer, the pages it cites, and the retrieved source
    chunks. When the document does not contain enough evidence, answers
    honestly instead of inventing facts.
    """
    try:
        result = request.app.state.chat.answer(session_id, body.question.strip(), body.top_k)
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.") from None
    except ChatError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ChatAnswer(**result)


@router.get("/documents/{session_id}/chat", response_model=ChatHistoryResponse)
def chat_history(request: Request, session_id: str) -> ChatHistoryResponse:
    """Conversation history of the current session (newest last)."""
    record = request.app.state.sessions.get(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    turns = request.app.state.sessions.get_history(session_id)
    return ChatHistoryResponse(
        session_id=session_id,
        turns=[
            ChatTurnOut(
                turn_index=turn.turn_index,
                question=turn.question,
                answer=turn.answer,
                status=turn.status,
                pages=turn.pages,
                created_at=turn.created_at,
            )
            for turn in turns
        ],
    )


@router.delete("/documents/{session_id}/chat", response_model=ClearHistoryResponse)
def clear_chat_history(request: Request, session_id: str) -> ClearHistoryResponse:
    """Clear the conversation but keep the uploaded document."""
    removed = request.app.state.sessions.clear_history(session_id)
    if not request.app.state.sessions.get(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return ClearHistoryResponse(session_id=session_id, cleared_turns=removed)

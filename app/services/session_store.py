"""In-memory session registry.

Sessions are intentionally ephemeral (no database, no user accounts): they live
in the process memory and expire after a configurable TTL. A background sweeper
deletes expired sessions together with their vector collections, and anything
left over from a previous process is wiped on startup (see main.py).

Consequence for the design: restarts clear all sessions. That is acceptable for
this project and documented in the README "Known limitations".
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass
class ChatTurn:
    """One completed question/answer exchange in a session's conversation."""

    turn_index: int          # 1-based
    question: str
    answer: str
    status: str              # "answer" | "no_evidence"
    pages: list[int]         # pages cited by the answer (empty for refusals)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SessionRecord:
    session_id: str
    filename: str
    status: str  # "processing" | "ready" | "failed"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    page_count: int = 0
    chunk_count: int = 0
    error: str | None = None
    history: list[ChatTurn] = field(default_factory=list)


class SessionStore:
    """Thread-safe dict of session_id -> SessionRecord."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionRecord] = {}

    def create(self, session_id: str, filename: str) -> SessionRecord:
        record = SessionRecord(session_id=session_id, filename=filename, status="processing")
        with self._lock:
            self._sessions[session_id] = record
        return record

    def get(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            return self._sessions.get(session_id)

    def mark_ready(self, session_id: str, page_count: int, chunk_count: int) -> None:
        with self._lock:
            record = self._sessions[session_id]
            record.status = "ready"
            record.page_count = page_count
            record.chunk_count = chunk_count
            record.error = None

    def mark_failed(self, session_id: str, error: str) -> None:
        with self._lock:
            record = self._sessions[session_id]
            record.status = "failed"
            record.error = error

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    # ---------------------------------------------------------------- chat history
    _MAX_TURNS = 100  # safety cap per session

    def append_turn(self, session_id: str, turn: ChatTurn) -> None:
        with self._lock:
            record = self._sessions.get(session_id)
            if record is not None:
                if len(record.history) >= self._MAX_TURNS:
                    record.history = record.history[-(self._MAX_TURNS - 1):]
                record.history.append(turn)

    def get_history(self, session_id: str) -> list[ChatTurn]:
        with self._lock:
            record = self._sessions.get(session_id)
            return list(record.history) if record else []

    def clear_history(self, session_id: str) -> int:
        """Drop the conversation but keep the document. Returns turns removed."""
        with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                return 0
            removed = len(record.history)
            record.history = []
            return removed

    def count_active(self) -> int:
        with self._lock:
            return len(self._sessions)

    def expired(self, ttl_minutes: int) -> list[str]:
        """IDs of sessions older than the TTL, whatever their status."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=ttl_minutes)
        with self._lock:
            return [
                sid
                for sid, record in self._sessions.items()
                if record.created_at < cutoff
            ]

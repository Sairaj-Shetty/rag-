"""ChromaDB vector storage — one collection per session for isolation.

Why one collection per session instead of one shared collection with a
``session_id`` metadata filter: deleting a whole session is a single
``delete_collection`` call, and a query can never accidentally cross sessions
even if a filter is forgotten. Simple and safe by construction.

Embeddings are L2-normalised, so ChromaDB's ``cosine`` space gives
``similarity = 1 - distance`` in the [0, 1] range.
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import Settings
from app.services.chunker import Chunk

SESSION_PREFIX = "session_"


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot fulfil a request."""


class VectorStore:
    """Thin wrapper around a persistent ChromaDB client."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        settings.ensure_dirs()
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

    # ---------------------------------------------------------------- sessions
    @staticmethod
    def _collection_name(session_id: str) -> str:
        return f"{SESSION_PREFIX}{session_id}"

    def create_session_collection(self, session_id: str):
        """Create (or recreate) the collection that stores one document."""
        name = self._collection_name(session_id)
        try:  # clear leftovers from a previous failed ingest with the same id
            self._client.delete_collection(name)
        except Exception:
            pass  # nothing to clear
        return self._client.create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def delete_session(self, session_id: str) -> None:
        """Drop the whole collection of a session. Missing = already gone."""
        try:
            self._client.delete_collection(self._collection_name(session_id))
        except Exception:
            pass

    def count_collections(self) -> int:
        """Total number of collections currently in the store (for tests/ops)."""
        return len(self._client.list_collections())

    def wipe_orphan_collections(self) -> int:
        """Delete collections from a previous process (sessions are in-memory).

        Returns how many collections were removed.
        """
        removed = 0
        for collection in self._client.list_collections():
            name = collection.name if hasattr(collection, "name") else str(collection)
            if name.startswith(SESSION_PREFIX):
                self._client.delete_collection(name)
                removed += 1
        return removed

    # ---------------------------------------------------------------- chunks
    def add_chunks(self, collection, chunks: list[Chunk], embeddings) -> None:
        """Index chunks with their page numbers in metadata."""
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"page_number": chunk.page_number} for chunk in chunks],
            embeddings=embeddings.tolist(),
        )

    def query(
        self, session_id: str, query_embedding, top_k: int
    ) -> list[dict]:
        """Semantic search inside ONE session. Returns chunk dicts sorted by similarity."""
        try:
            collection = self._client.get_collection(self._collection_name(session_id))
        except Exception as exc:
            raise VectorStoreError(
                f"No vector collection exists for session '{session_id}'."
            ) from exc

        count = collection.count()
        if count == 0:
            return []

        response = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for chunk_id, metadata, document, distance in zip(
            response["ids"][0],
            response["metadatas"][0],
            response["documents"][0],
            response["distances"][0],
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "page_number": int(metadata["page_number"]),
                    "text": document,
                    "similarity": similarity,
                }
            )
        return results

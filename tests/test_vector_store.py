"""Unit tests for the ChromaDB vector store wrapper."""

import pytest

from app.services.chunker import Chunk
from app.services.embeddings import HashEmbedder
from app.services.vector_store import VectorStore, VectorStoreError


@pytest.fixture
def store(settings):
    return VectorStore(settings)


@pytest.fixture
def embedder():
    return HashEmbedder(dim=256)


def _add(store, session_id, texts_pages):
    chunks = [Chunk(f"c{i:04d}_p{p}", t, p) for i, (t, p) in enumerate(texts_pages)]
    collection = store.create_session_collection(session_id)
    store.add_chunks(collection, chunks, HashEmbedder(dim=256).encode([c.text for c in chunks]))
    return chunks


def test_add_and_query_returns_page_metadata(store, embedder):
    _add(store, "a" * 32, [("Employees get 21 days annual leave.", 1), ("Revenue 10.5 million 2025.", 3)])

    query = embedder.encode(["annual leave days allowed"])[0]
    results = store.query("a" * 32, query, top_k=2)

    assert len(results) == 2
    assert results[0]["page_number"] == 1
    assert "annual leave" in results[0]["text"]
    assert 0.0 <= results[0]["similarity"] <= 1.0
    # Sorted best-first by cosine similarity.
    assert results[0]["similarity"] >= results[1]["similarity"]


def test_query_in_missing_session_raises(store):
    with pytest.raises(VectorStoreError):
        store.query("b" * 32, [0.1] * 256, top_k=2)


def test_delete_session_removes_collection(store):
    _add(store, "c" * 32, [("some text", 1)])
    assert store.count_collections() == 1

    store.delete_session("c" * 32)
    assert store.count_collections() == 0


def test_sessions_are_isolated_in_one_store(store, embedder):
    _add(store, "d" * 32, [("Leave policy 21 days.", 1)])
    _add(store, "e" * 32, [("Hardware segment revenue.", 2)])

    query = embedder.encode(["revenue hardware"])[0]
    results = store.query("e" * 32, query, top_k=5)

    assert len(results) == 1  # only session e's single chunk
    assert "hardware" in results[0]["text"].lower()


def test_wipe_orphans_removes_only_session_collections(store):
    _add(store, "f" * 32, [("text", 1)])
    _add(store, "a1" * 16, [("text", 1)])
    client = store._client
    client.create_collection(name="keepme")  # not a session collection

    removed = store.wipe_orphan_collections()

    assert removed == 2
    assert store.count_collections() == 1


def test_recreating_same_session_collection_is_safe(store):
    _add(store, "0" * 32, [("first version", 1)])
    _add(store, "0" * 32, [("second version", 2)])  # recreate after failed ingest

    results = store.query("0" * 32, HashEmbedder(dim=256).encode(["second version"])[0], 2)
    assert len(results) == 1
    assert "second version" in results[0]["text"]

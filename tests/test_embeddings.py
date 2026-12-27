"""Unit tests for the embedding backends (offline hash backend)."""

import numpy as np
import pytest

from app.config import Settings
from app.services.embeddings import EmbeddingError, EmbeddingService, HashEmbedder


def test_hash_embeddings_have_configured_dimension():
    vectors = HashEmbedder(dim=256).encode(["annual leave", "revenue report"])
    assert vectors.shape == (2, 256)


def test_hash_embeddings_are_deterministic():
    embedder = HashEmbedder(dim=256)
    a = embedder.encode(["employees get 21 days annual leave"])
    b = embedder.encode(["employees get 21 days annual leave"])
    np.testing.assert_array_equal(a, b)


def test_hash_embeddings_are_l2_normalized():
    vectors = HashEmbedder(dim=128).encode(["company revenue segments", "leave policy"])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


def test_different_texts_get_different_vectors():
    vectors = HashEmbedder(dim=256).encode(["annual leave policy", "cloud services revenue"])
    assert not np.allclose(vectors[0], vectors[1])


def test_stopword_only_text_does_not_produce_nan():
    vectors = HashEmbedder(dim=128).encode(["the and of to"])
    assert np.isfinite(vectors).all()


def test_related_texts_score_higher_than_unrelated():
    embedder = HashEmbedder(dim=1024)  # wide space -> collisions are negligible
    docs = embedder.encode(
        [
            "employees get 21 days paid annual leave every year",
            "revenue was 10.5 million dollars in 2025",
        ]
    )
    query_related = embedder.encode(["how many annual leave days are allowed"])[0]
    query_unrelated = embedder.encode(["capital of France Paris cuisine"])[0]

    sim_related = float(docs[0] @ query_related)
    sim_unrelated = float(docs[1] @ query_unrelated)
    # The related pair shares real content words; the unrelated pair shares none.
    assert sim_related > 0.2
    assert sim_unrelated < 0.05


def test_service_builds_configured_backend():
    settings = Settings(embedding_backend="hash", embedding_dim=64, _env_file=None)
    service = EmbeddingService(settings)
    assert service.backend_name == "hash"
    assert service.model_name == "hash-64d"
    vectors = service.encode(["leave", "revenue"])
    assert vectors.shape == (2, 64)


def test_service_rejects_unknown_backend():
    settings = Settings(embedding_backend="does_not_exist", _env_file=None)
    with pytest.raises(EmbeddingError):
        EmbeddingService(settings)


def test_encode_empty_list_is_safe():
    service = EmbeddingService(Settings(embedding_backend="hash", embedding_dim=64, _env_file=None))
    vectors = service.encode([])
    assert vectors.shape == (0, 64)

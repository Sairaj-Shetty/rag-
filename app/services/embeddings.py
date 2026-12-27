"""Local embedding generation — no external AI APIs.

Backends:
- ``sentence_transformers``: the real local model (all-MiniLM-L6-v2 by default).
  Runs on CPU or CUDA. Weights are downloaded once from the Hugging Face Hub at
  setup time (or loaded from a local directory), then all inference is local.
- ``hash``: a tiny deterministic lexical embedder (bag of tokens via hashing).
  Used ONLY by automated tests / CI where network downloads are unavailable.
  It is not a semantic model and is never used in production.

Both backends return L2-normalised float32 vectors, so cosine similarity is a
simple dot product and ChromaDB's cosine distance maps to similarity in [0, 1].
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from app.config import Settings


class EmbeddingError(RuntimeError):
    """Raised when the embedding backend cannot be loaded or used."""


class BaseEmbedder:
    """Interface both backends implement."""

    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class HashEmbedder(BaseEmbedder):
    """Deterministic hashed bag-of-tokens embedder — for tests only.

    Not semantic: it only captures exact token overlap. That is enough to test
    the full pipeline (chunk -> embed -> index -> retrieve) without network
    access. A small stop-word list keeps common words from creating fake
    similarity between unrelated texts.
    """

    _TOKEN = re.compile(r"[a-z0-9]+")
    _STOPWORDS = frozenset(
        "a an the and or of to in on for with is are was were be been it this that "
        "at by from as but if then than so we you they he she i my your our their "
        "what which who how when where why can could should would will may might do "
        "does did not no yes about into over under again more most some any".split()
    )

    def __init__(self, dim: int = 384) -> None:
        self.dimension = dim

    @staticmethod
    def _variants(token: str) -> list[str]:
        """Token + its singular form, so "leaves" and "leave" share one bucket."""
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return [token, token[:-1]]
        return [token]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self._TOKEN.findall(text.lower()):
                if token in self._STOPWORDS or token.isdigit():
                    continue
                # Light plural normalisation ("leaves" -> "leave") so the offline
                # backend is not brittle to singular/plural differences.
                for variant in self._variants(token):
                    digest = hashlib.blake2b(variant.encode("utf-8"), digest_size=8).digest()
                    index = int.from_bytes(digest, "big") % self.dimension
                    vectors[row, index] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class SentenceTransformerEmbedder(BaseEmbedder):
    """Real local embeddings via the sentence-transformers library."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None  # loaded lazily, once per process
        self.dimension = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on install
            raise EmbeddingError(
                "sentence-transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc

        # Local directory wins over the Hub name (useful for offline machines).
        source = (
            str(self._settings.embedding_model_path)
            if self._settings.embedding_model_path
            else self._settings.embedding_model
        )
        try:
            self._model = SentenceTransformer(source, device=self._resolve_device())
            # sentence-transformers renamed this accessor in v5.
            if hasattr(self._model, "get_embedding_dimension"):
                self.dimension = int(self._model.get_embedding_dimension())
            else:
                self.dimension = int(self._model.get_sentence_embedding_dimension())
        except Exception as exc:
            raise EmbeddingError(f"Could not load embedding model '{source}': {exc}") from exc

    def _resolve_device(self) -> str:
        preference = self._settings.embedding_device
        if preference != "auto":
            return preference
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        vectors = self._model.encode(
            texts,
            batch_size=self._settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


_BACKENDS = {
    "sentence_transformers": SentenceTransformerEmbedder,
    "hash": lambda s: HashEmbedder(s.embedding_dim),
}


class EmbeddingService:
    """Facade used by the app: builds the configured backend once, caches it."""

    def __init__(self, settings: Settings) -> None:
        backend = settings.embedding_backend
        if backend not in _BACKENDS:
            raise EmbeddingError(
                f"Unknown embedding backend '{backend}'. "
                f"Choose one of: {', '.join(_BACKENDS)}."
            )
        self._impl: BaseEmbedder = _BACKENDS[backend](settings)
        self.backend_name = backend
        self.model_name = (
            settings.embedding_model if backend == "sentence_transformers" else f"hash-{settings.embedding_dim}d"
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts; returns an (n, dimension) float32 array."""
        if not texts:
            return np.zeros((0, self._impl.dimension), dtype=np.float32)
        return self._impl.encode(texts)

    def encode_query(self, text: str) -> np.ndarray:
        """Embed a single user query (same model as indexing — required)."""
        return self.encode([text])[0]

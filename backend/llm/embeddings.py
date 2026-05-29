"""
Embedding & Reranker Models — Lazy-loaded singletons.

These are shared across:
- Semantic Memory (Tier 2)
- Auto-Dictionary (Tier 3 — for fuzzy matching)
- Confidence Scorer (Phase 4 — for embedding similarity component)

By using singletons, the model loads only ONCE per process, not per use.
"""

from threading import Lock

import numpy as np

from backend.core.config import get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# BGE-M3 Embedding Model
# ============================================================

class EmbeddingModel:
    """
    Lazy-loaded singleton wrapper for BGE-M3 embeddings.
    Loads the model only on first encode() call.
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def _initialize(self) -> None:
        if self._initialized:
            return

        settings = get_settings()
        cfg = settings.llm.embedding_model

        log.info(f"Loading embedding model: {cfg.name}...")

        # Lazy import — don't force sentence-transformers at module import time
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            cfg.name,
            device=cfg.device,
            trust_remote_code=True,
        )
        self.model.max_seq_length = cfg.max_seq_length
        self.batch_size = cfg.batch_size
        self.dimension = cfg.dimension
        self._initialized = True
        log.info(f"✓ Embedding model loaded (dim={cfg.dimension}, device={cfg.device})")

    def encode(self, texts: list[str] | str, normalize: bool = True) -> np.ndarray:
        """
        Encode text(s) into embedding vectors.

        Args:
            texts: Single string or list of strings
            normalize: L2-normalize (required for cosine similarity)

        Returns:
            numpy array of shape (N, dim)
        """
        self._initialize()

        if isinstance(texts, str):
            texts = [texts]

        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode one string, return 1D array."""
        return self.encode([text], normalize=normalize)[0]

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Cosine similarity between two L2-normalized vectors."""
        return float(np.dot(vec1, vec2))


# ============================================================
# BGE Reranker Model
# ============================================================

class Reranker:
    """
    Lazy-loaded reranker for refining vector search results.
    Vector search is fast but coarse; reranker improves precision.
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def _initialize(self) -> None:
        if self._initialized:
            return

        settings = get_settings()
        cfg = settings.llm.reranker_model

        log.info(f"Loading reranker: {cfg.name}...")

        from FlagEmbedding import FlagReranker
        self.model = FlagReranker(cfg.name, use_fp16=(cfg.device == "cuda"))
        self.batch_size = cfg.batch_size
        self._initialized = True
        log.info("✓ Reranker loaded")

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        """
        Score query against each candidate.

        Returns:
            List of relevance scores (higher = better), same length as candidates
        """
        self._initialize()
        if not candidates:
            return []

        pairs = [[query, c] for c in candidates]
        scores = self.model.compute_score(pairs, batch_size=self.batch_size)

        # Single-pair returns float; multi returns list
        if isinstance(scores, float):
            scores = [scores]
        return scores


# ============================================================
# Convenience accessors
# ============================================================

def get_embedder() -> EmbeddingModel:
    """Get the shared embedding model singleton."""
    return EmbeddingModel()


def get_reranker() -> Reranker:
    """Get the shared reranker singleton."""
    return Reranker()

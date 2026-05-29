"""
Tier 2 Memory: Semantic Memory (Vector Similarity).

Uses BGE-M3 embeddings + LanceDB for fast vector search.
Catches cases that are paraphrased or worded differently from cached ones.

Routing logic:
- Top match similarity >= exact_threshold (0.92) → use its classification
- Top matches >= few_shot_threshold (0.75) → return them as examples for LLM
- Otherwise → return empty, caller falls through to LLM cold

Storage: LanceDB (Parquet-based, no server, fast).
"""

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, Field

from backend.core.config import get_absolute_path, get_settings
from backend.llm.embeddings import get_embedder, get_reranker
from backend.utils.logger import get_logger

if TYPE_CHECKING:
    import lancedb  # noqa
    import pyarrow as pa  # noqa

log = get_logger(__name__)


# ============================================================
# Data Models
# ============================================================

class SemanticMatch(BaseModel):
    """A semantic match from vector memory."""
    text: str
    sector: str
    category: str
    sub_category: str
    root_cause: str
    closure: str

    overall_confidence: float = 0.0
    similarity: float = 0.0          # Cosine similarity 0.0 - 1.0


class SemanticLookupResult(BaseModel):
    """Result of looking up a case in semantic memory."""
    exact_match: SemanticMatch | None = None
    few_shot_examples: list[SemanticMatch] = Field(default_factory=list)

    @property
    def has_exact_match(self) -> bool:
        return self.exact_match is not None

    @property
    def has_examples(self) -> bool:
        return len(self.few_shot_examples) > 0


# ============================================================
# Semantic Memory Store
# ============================================================

class SemanticMemory:
    """Vector-based semantic memory for similar-case retrieval."""

    TABLE_NAME = "classifications"

    def __init__(self, db_path: Path | str | None = None):
        # Lazy import (lancedb is heavy)
        import lancedb
        import pyarrow as pa
        self._lancedb = lancedb
        self._pa = pa

        settings = get_settings()
        cfg = settings.memory.semantic_memory

        self.db_path = Path(db_path) if db_path else get_absolute_path(cfg.db_path)
        self.exact_threshold = cfg.similarity_threshold_exact
        self.few_shot_threshold = cfg.similarity_threshold_few_shot
        self.top_k = cfg.top_k_examples
        self.use_rerank = cfg.rerank
        self._lock = Lock()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.db_path))

        self.embedder = get_embedder()
        self.reranker = get_reranker() if self.use_rerank else None

        self._ensure_table()
        log.info(f"✓ Semantic memory ready: {self.db_path}")

    def _ensure_table(self) -> None:
        """Create the table with the correct schema if missing."""
        if self.TABLE_NAME in self.db.table_names():
            self.table = self.db.open_table(self.TABLE_NAME)
            return

        pa = self._pa
        schema = pa.schema([
            pa.field("vector", pa.list_(pa.float32(), list_size=1024)),  # BGE-M3 dim
            pa.field("text", pa.string()),
            pa.field("sector", pa.string()),
            pa.field("category", pa.string()),
            pa.field("sub_category", pa.string()),
            pa.field("root_cause", pa.string()),
            pa.field("closure", pa.string()),
            pa.field("overall_confidence", pa.float32()),
        ])
        self.table = self.db.create_table(self.TABLE_NAME, schema=schema)
        log.info(f"Created LanceDB table '{self.TABLE_NAME}'")

    # ----- Public API -----

    def lookup(self, text: str) -> SemanticLookupResult:
        """Search for semantically similar past cases."""
        if len(self.table) == 0:
            return SemanticLookupResult()

        # Compute query embedding
        query_vec = self.embedder.encode_single(text)

        # Search top-K (LanceDB returns L2 distance for L2-normalized vectors)
        results = self.table.search(query_vec).limit(self.top_k).to_list()
        if not results:
            return SemanticLookupResult()

        # Convert L2 distance to cosine similarity (for L2-normalized vectors)
        # cosine_sim = 1 - (L2_dist^2) / 2
        candidates = []
        for r in results:
            l2_dist = r.get("_distance", float("inf"))
            cos_sim = max(0.0, 1.0 - (l2_dist ** 2) / 2.0)
            candidates.append((cos_sim, r))

        # Optional rerank for precision
        if self.use_rerank and len(candidates) > 1 and self.reranker:
            texts = [c[1]["text"] for c in candidates]
            rerank_scores = self.reranker.rerank(text, texts)

            # Combine 70% rerank + 30% cosine
            combined = []
            for (cos, row), rerank in zip(candidates, rerank_scores, strict=False):
                # Sigmoid to normalize rerank logits → [0, 1]
                rerank_norm = 1.0 / (1.0 + np.exp(-rerank))
                final = 0.7 * rerank_norm + 0.3 * cos
                combined.append((final, row))
            candidates = sorted(combined, key=lambda x: -x[0])

        # Build result
        result = SemanticLookupResult()
        top_sim, top_row = candidates[0]

        # Exact match → use directly
        if top_sim >= self.exact_threshold:
            result.exact_match = self._row_to_match(top_row, top_sim)
            log.debug(f"Semantic exact match (sim={top_sim:.3f})")
            return result

        # Otherwise collect few-shot examples
        for sim, row in candidates:
            if sim >= self.few_shot_threshold:
                result.few_shot_examples.append(self._row_to_match(row, sim))

        if result.few_shot_examples:
            log.debug(
                f"Found {len(result.few_shot_examples)} few-shot examples "
                f"(top sim={candidates[0][0]:.3f})"
            )
        return result

    def add(
        self,
        text: str,
        sector: str,
        category: str,
        sub_category: str,
        root_cause: str,
        closure: str,
        overall_confidence: float,
    ) -> None:
        """Add a single classified case."""
        self.add_batch([{
            "text": text,
            "sector": sector,
            "category": category,
            "sub_category": sub_category,
            "root_cause": root_cause,
            "closure": closure,
            "overall_confidence": overall_confidence,
        }])

    def add_batch(self, items: list[dict]) -> None:
        """Bulk add classified cases."""
        if not items:
            return

        texts = [item["text"] for item in items]
        vectors = self.embedder.encode(texts).tolist()

        rows = []
        for item, vec in zip(items, vectors, strict=False):
            rows.append({
                "vector": vec,
                "text": item["text"],
                "sector": item["sector"],
                "category": item["category"],
                "sub_category": item["sub_category"],
                "root_cause": item["root_cause"],
                "closure": item["closure"],
                "overall_confidence": float(item.get("overall_confidence", 0.0)),
            })

        with self._lock:
            self.table.add(rows)
        log.debug(f"Added {len(rows)} entries to semantic memory")

    # ----- Helpers -----

    def _row_to_match(self, row: dict, similarity: float) -> SemanticMatch:
        return SemanticMatch(
            text=row["text"],
            sector=row["sector"],
            category=row["category"],
            sub_category=row["sub_category"],
            root_cause=row["root_cause"],
            closure=row["closure"],
            overall_confidence=float(row["overall_confidence"]),
            similarity=float(similarity),
        )

    def stats(self) -> dict:
        return {
            "total_entries": len(self.table),
            "table_name": self.TABLE_NAME,
            "embedding_dim": self.embedder.dimension if self.embedder._initialized else "not loaded",
        }

    def clear(self) -> None:
        """Drop and recreate the table."""
        with self._lock:
            if self.TABLE_NAME in self.db.table_names():
                self.db.drop_table(self.TABLE_NAME)
            self._ensure_table()
        log.warning("Semantic memory cleared")


# ============================================================
# Quick test (requires sentence-transformers + lancedb)
# ============================================================

if __name__ == "__main__":
    print("Testing Semantic Memory (first run downloads BGE-M3, ~1.2GB)...\n")
    mem = SemanticMemory()

    print("Adding test entries...")
    mem.add_batch([
        {
            "text": "Customer cannot login to mobile app, password reset failed",
            "sector": "Digital Government & e-Services",
            "category": "Authentication & Access",
            "sub_category": "Login Failure",
            "root_cause": "System Error",
            "closure": "Yes",
            "overall_confidence": 0.92,
        },
        {
            "text": "Payment deducted but transaction shows failed",
            "sector": "Finance, Fees & Payments",
            "category": "Payment Reconciliation",
            "sub_category": "Payment Mismatch",
            "root_cause": "Gateway Delay",
            "closure": "Partial",
            "overall_confidence": 0.88,
        },
        {
            "text": "العميل لا يستطيع تسجيل الدخول إلى التطبيق",
            "sector": "Digital Government & e-Services",
            "category": "Authentication & Access",
            "sub_category": "Login Failure",
            "root_cause": "System Error",
            "closure": "Yes",
            "overall_confidence": 0.90,
        },
    ])

    # Cross-lingual query
    print("\nQuery (English): 'User unable to sign in'")
    r = mem.lookup("User unable to sign in to the application")
    print(f"  Exact: {r.has_exact_match}, Examples: {len(r.few_shot_examples)}")
    for ex in r.few_shot_examples[:3]:
        print(f"    - sim={ex.similarity:.3f}: {ex.text[:60]}...")

    print(f"\nStats: {mem.stats()}")
    print("\n✅ Semantic Memory OK")

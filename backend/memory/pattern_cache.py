"""
Tier 1 Memory: Pattern Cache (Exact-Match Retrieval).

Uses xxHash for fast hashing and SQLite for persistent storage.
Returns cached classifications in <1ms — bypasses both vector search AND LLM.

How it works:
1. Normalize text (lowercase, collapse whitespace)
2. Hash with xxh64 (faster than MD5/SHA)
3. Look up in SQLite
4. Hit → return immediately
5. Miss → caller falls through to Tier 2

Storage schema:
- text_hash (PK): xxh64 of normalized text
- original_text: first 500 chars (debugging only)
- 6 classification columns
- confidence_breakdown: JSON of the 6-source confidence (for re-use)
- hit_count + timestamps (analytics + LRU)
"""

import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import xxhash
from pydantic import BaseModel, Field

from backend.core.config import get_absolute_path, get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Data Model
# ============================================================

class CachedClassification(BaseModel):
    """A classification stored in the cache."""
    sector: str
    category: str
    sub_category: str
    root_cause: str
    closure: str

    # Composite confidence (computed by Phase 4 confidence_scorer)
    overall_confidence: float = 0.0
    confidence_breakdown: dict = Field(default_factory=dict)
    confidence_summary: str = ""  # The formatted "AI Confidence" string

    # Metadata
    hit_count: int = 0


# ============================================================
# Pattern Cache Implementation
# ============================================================

class PatternCache:
    """
    Exact-match cache using xxh64 hashing.
    Thread-safe via internal lock (SQLite WAL mode for concurrent reads).
    """

    def __init__(self, db_path: Path | str | None = None):
        settings = get_settings()
        cfg = settings.memory.pattern_cache

        self.db_path = Path(db_path) if db_path else get_absolute_path(cfg.db_path)
        self.normalize = cfg.normalize_text
        self.max_entries = cfg.max_entries
        self._lock = Lock()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        log.info(f"✓ Pattern cache ready: {self.db_path}")

    # ----- Schema -----

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS pattern_cache (
                    text_hash             TEXT PRIMARY KEY,
                    original_text         TEXT NOT NULL,
                    sector                TEXT NOT NULL,
                    category              TEXT NOT NULL,
                    sub_category          TEXT NOT NULL,
                    root_cause            TEXT NOT NULL,
                    closure               TEXT NOT NULL,
                    overall_confidence    REAL NOT NULL,
                    confidence_breakdown  TEXT NOT NULL,
                    confidence_summary    TEXT NOT NULL,
                    hit_count             INTEGER DEFAULT 0,
                    created_at            REAL NOT NULL,
                    last_accessed_at      REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_last_accessed
                    ON pattern_cache(last_accessed_at);
                CREATE INDEX IF NOT EXISTS idx_hit_count
                    ON pattern_cache(hit_count DESC);
            """)
            conn.commit()

    @contextmanager
    def _connect(self):
        """WAL mode for concurrent reads."""
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA cache_size=-64000;")
        try:
            yield conn
        finally:
            conn.close()

    # ----- Text normalization & hashing -----

    def _normalize_text(self, text: str) -> str:
        """Normalize for consistent hashing — same logical content → same hash."""
        if not self.normalize or not text:
            return text or ""
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        # Remove zero-width chars (sometimes appear in CRM data)
        text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
        return text

    def _hash(self, text: str) -> str:
        """xxh64 hex digest (16 chars)."""
        return xxhash.xxh64(self._normalize_text(text).encode("utf-8")).hexdigest()

    # ----- Public API -----

    def get(self, text: str) -> CachedClassification | None:
        """Look up by exact (normalized) text match."""
        text_hash = self._hash(text)

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT sector, category, sub_category, root_cause, closure,
                       overall_confidence, confidence_breakdown, confidence_summary,
                       hit_count
                FROM pattern_cache
                WHERE text_hash = ?
                """,
                (text_hash,),
            ).fetchone()

            if row is None:
                return None

            # Update hit count + access time
            conn.execute(
                """
                UPDATE pattern_cache
                SET hit_count = hit_count + 1, last_accessed_at = ?
                WHERE text_hash = ?
                """,
                (time.time(), text_hash),
            )
            conn.commit()

            return CachedClassification(
                sector=row[0],
                category=row[1],
                sub_category=row[2],
                root_cause=row[3],
                closure=row[4],
                overall_confidence=row[5],
                confidence_breakdown=json.loads(row[6]) if row[6] else {},
                confidence_summary=row[7] or "",
                hit_count=row[8] + 1,
            )

    def put(self, text: str, classification: CachedClassification) -> None:
        """Store a classification (upsert)."""
        text_hash = self._hash(text)
        now = time.time()
        preview = (text or "")[:500]

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pattern_cache (
                    text_hash, original_text,
                    sector, category, sub_category, root_cause, closure,
                    overall_confidence, confidence_breakdown, confidence_summary,
                    hit_count, created_at, last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    text_hash, preview,
                    classification.sector, classification.category,
                    classification.sub_category, classification.root_cause,
                    classification.closure,
                    classification.overall_confidence,
                    json.dumps(classification.confidence_breakdown, ensure_ascii=False),
                    classification.confidence_summary,
                    now, now,
                ),
            )
            conn.commit()

    def put_batch(self, items: list[tuple[str, CachedClassification]]) -> None:
        """Bulk insert."""
        now = time.time()
        rows = []
        for text, c in items:
            rows.append((
                self._hash(text), (text or "")[:500],
                c.sector, c.category, c.sub_category, c.root_cause, c.closure,
                c.overall_confidence,
                json.dumps(c.confidence_breakdown, ensure_ascii=False),
                c.confidence_summary,
                now, now,
            ))

        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO pattern_cache (
                    text_hash, original_text,
                    sector, category, sub_category, root_cause, closure,
                    overall_confidence, confidence_breakdown, confidence_summary,
                    hit_count, created_at, last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                rows,
            )
            conn.commit()
        log.debug(f"Bulk inserted {len(rows)} cache entries")

    # ----- Maintenance -----

    def prune_lru(self) -> int:
        """Remove LRU entries if over max_entries."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM pattern_cache").fetchone()[0]
            if count <= self.max_entries:
                return 0
            to_remove = count - self.max_entries
            conn.execute(
                """
                DELETE FROM pattern_cache
                WHERE text_hash IN (
                    SELECT text_hash FROM pattern_cache
                    ORDER BY last_accessed_at ASC LIMIT ?
                )
                """,
                (to_remove,),
            )
            conn.commit()
        log.info(f"Pruned {to_remove} LRU entries")
        return to_remove

    def stats(self) -> dict:
        """Cache statistics."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT COUNT(*), SUM(hit_count),
                       AVG(overall_confidence), MAX(hit_count)
                FROM pattern_cache
            """).fetchone()
        return {
            "total_entries": row[0] or 0,
            "total_hits": row[1] or 0,
            "avg_confidence": round(row[2] or 0.0, 3),
            "max_hits_single_entry": row[3] or 0,
            "db_size_mb": round(self.db_path.stat().st_size / 1024 / 1024, 2)
                          if self.db_path.exists() else 0.0,
        }

    def clear(self) -> None:
        """Clear all entries (caution!)."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM pattern_cache")
            conn.commit()
        log.warning("Pattern cache cleared")


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("Testing Pattern Cache...\n")
    cache = PatternCache()
    cache.clear()

    cls = CachedClassification(
        sector="Digital Government & e-Services",
        category="Authentication & Access",
        sub_category="Login Failure",
        root_cause="System Error",
        closure="Yes",
        overall_confidence=0.92,
        confidence_breakdown={"emb_sim": 0.95, "tax_match": 1.0, "rules": 0.9},
        confidence_summary="92% [High] · Sec:95 Cat:90 SubC:88 Cause:85 Close:95",
    )

    # Test 1: Miss
    assert cache.get("never seen") is None
    print("Test 1 (Miss): ✓")

    # Test 2: Put and Get
    cache.put("Login failure on mobile app", cls)
    r = cache.get("Login failure on mobile app")
    assert r is not None and r.sector == cls.sector
    print(f"Test 2 (Hit): ✓ — confidence={r.overall_confidence}")

    # Test 3: Normalization
    r = cache.get("LOGIN FAILURE  ON MOBILE APP")
    assert r is not None
    print("Test 3 (Normalized): ✓")

    # Test 4: Arabic
    cache.put("مشكلة بتسجيل الدخول", cls)
    assert cache.get("مشكلة بتسجيل الدخول") is not None
    print("Test 4 (Arabic): ✓")

    # Test 5: Stats
    print(f"\nStats: {cache.stats()}")
    print("\n✅ Pattern Cache OK")

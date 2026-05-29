"""
Tier 3 Memory: Auto-Dictionary (Self-Building Vocabulary).

Manages two evolving dictionaries:
- Sub Categories (e.g., "Login Failure", "Payment Reversal")
- Root Causes (e.g., "System Error", "User Mistake")

Bottom-up approach (per user request):
1. Starts EMPTY — no pre-populated values
2. System proposes values as it classifies
3. Before adding a NEW value, checks if a similar one already exists
4. If similarity > merge_threshold → reuse canonical form
5. Otherwise → add as new canonical value
6. Tracks frequency for analytics

This ensures vocabulary stays "Standardized" — no duplicates like
"Login Failure" vs "Login Failures" vs "Failed Login".
"""

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import numpy as np
from pydantic import BaseModel

from backend.core.config import get_absolute_path, get_settings
from backend.llm.embeddings import get_embedder
from backend.utils.logger import get_logger

log = get_logger(__name__)


# Constants for the two dictionary types
DICT_SUB_CATEGORY = "sub_category"
DICT_ROOT_CAUSE = "root_cause"


# ============================================================
# Data Models
# ============================================================

class DictionaryEntry(BaseModel):
    """A canonical entry."""
    canonical_value: str
    frequency: int
    created_at: float
    last_used_at: float


class ResolveResult(BaseModel):
    """Result of resolving a proposed value."""
    canonical_value: str           # Value to use (existing or new)
    is_new: bool                   # True if newly added
    matched_similarity: float = 0.0  # Similarity to matched entry (if reused)
    exact_match: bool = False      # True if exact case-insensitive reuse


# ============================================================
# Auto-Dictionary
# ============================================================

class AutoDictionary:
    """
    Self-building dictionary that prevents duplicates via fuzzy matching.
    Each dict type lives in its own SQLite table.
    """

    def __init__(self, db_path: Path | str | None = None):
        settings = get_settings()
        cfg = settings.memory.dictionary

        self.db_path = Path(db_path) if db_path else get_absolute_path(cfg.db_path)
        self.auto_merge = cfg.auto_merge
        self.merge_threshold = cfg.merge_threshold
        self.min_frequency = cfg.min_frequency_to_keep
        self._lock = Lock()
        self._embedder = get_embedder()

        # In-memory embedding cache (invalidated on add)
        self._embedding_cache: dict[str, dict[str, np.ndarray]] = {
            DICT_SUB_CATEGORY: {},
            DICT_ROOT_CAUSE: {},
        }
        self._cache_dirty: dict[str, bool] = {
            DICT_SUB_CATEGORY: True,
            DICT_ROOT_CAUSE: True,
        }

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        log.info(f"✓ Auto-Dictionary ready: {self.db_path}")

    def _init_db(self) -> None:
        with self._connect() as conn:
            for dn in (DICT_SUB_CATEGORY, DICT_ROOT_CAUSE):
                conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS dict_{dn} (
                        canonical_value TEXT PRIMARY KEY,
                        frequency       INTEGER NOT NULL DEFAULT 1,
                        created_at      REAL NOT NULL,
                        last_used_at    REAL NOT NULL
                    )
                """)
                conn.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_{dn}_freq
                    ON dict_{dn}(frequency DESC)
                """)
            conn.commit()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
        finally:
            conn.close()

    # ----- Public API: resolve a proposed value -----

    def resolve(self, dict_name: str, proposed_value: str) -> ResolveResult:
        """
        Resolve a proposed value:
        - Exact (case-insensitive) match → reuse
        - Fuzzy match (similarity > merge_threshold) → reuse canonical
        - No match → add as new
        """
        self._validate_dict_name(dict_name)

        proposed = self._clean_value(proposed_value)
        if not proposed:
            return ResolveResult(canonical_value="Other", is_new=False)

        # Exact match (case-insensitive)
        existing = self._find_exact(dict_name, proposed)
        if existing:
            self._increment_frequency(dict_name, existing)
            return ResolveResult(
                canonical_value=existing,
                is_new=False,
                matched_similarity=1.0,
                exact_match=True,
            )

        # Fuzzy match via embeddings
        if self.auto_merge:
            match = self._find_fuzzy(dict_name, proposed)
            if match:
                canonical, sim = match
                self._increment_frequency(dict_name, canonical)
                log.debug(f"Fuzzy: '{proposed}' → '{canonical}' (sim={sim:.3f})")
                return ResolveResult(
                    canonical_value=canonical,
                    is_new=False,
                    matched_similarity=sim,
                    exact_match=False,
                )

        # No match → add as new
        self._add_new(dict_name, proposed)
        return ResolveResult(canonical_value=proposed, is_new=True)

    # ----- Lookups -----

    def _find_exact(self, dict_name: str, value: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT canonical_value FROM dict_{dict_name} "
                f"WHERE LOWER(canonical_value) = LOWER(?) LIMIT 1",
                (value,),
            ).fetchone()
            return row[0] if row else None

    def _find_fuzzy(self, dict_name: str, value: str) -> tuple[str, float] | None:
        """Return (canonical, similarity) if similarity >= merge_threshold."""
        all_values = self.list_values(dict_name)
        if not all_values:
            return None

        self._refresh_embedding_cache(dict_name, all_values)
        query_vec = self._embedder.encode_single(value)

        best_value = None
        best_sim = -1.0
        for canonical, vec in self._embedding_cache[dict_name].items():
            sim = float(np.dot(query_vec, vec))
            if sim > best_sim:
                best_sim = sim
                best_value = canonical

        if best_value and best_sim >= self.merge_threshold:
            return (best_value, best_sim)
        return None

    def _refresh_embedding_cache(self, dict_name: str, values: list[str]) -> None:
        """Recompute embeddings if dirty, or just add new values."""
        if not self._cache_dirty[dict_name]:
            missing = [v for v in values if v not in self._embedding_cache[dict_name]]
            if missing:
                new_vecs = self._embedder.encode(missing)
                for v, vec in zip(missing, new_vecs, strict=False):
                    self._embedding_cache[dict_name][v] = vec
            return

        self._embedding_cache[dict_name] = {}
        if values:
            vecs = self._embedder.encode(values)
            for v, vec in zip(values, vecs, strict=False):
                self._embedding_cache[dict_name][v] = vec
        self._cache_dirty[dict_name] = False

    # ----- Mutations -----

    def _add_new(self, dict_name: str, value: str) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                f"INSERT OR IGNORE INTO dict_{dict_name} "
                f"(canonical_value, frequency, created_at, last_used_at) "
                f"VALUES (?, 1, ?, ?)",
                (value, now, now),
            )
            conn.commit()
        self._cache_dirty[dict_name] = True
        log.debug(f"Added new {dict_name}: '{value}'")

    def _increment_frequency(self, dict_name: str, canonical: str) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE dict_{dict_name} "
                f"SET frequency = frequency + 1, last_used_at = ? "
                f"WHERE canonical_value = ?",
                (now, canonical),
            )
            conn.commit()

    # ----- Queries -----

    def list_values(self, dict_name: str, sort_by: str = "frequency") -> list[str]:
        """List canonical values."""
        self._validate_dict_name(dict_name)
        order = "frequency DESC, canonical_value" if sort_by == "frequency" else "canonical_value"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT canonical_value FROM dict_{dict_name} ORDER BY {order}"
            ).fetchall()
        return [r[0] for r in rows]

    def list_entries(self, dict_name: str) -> list[DictionaryEntry]:
        """Return full entries with metadata."""
        self._validate_dict_name(dict_name)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT canonical_value, frequency, created_at, last_used_at "
                f"FROM dict_{dict_name} ORDER BY frequency DESC"
            ).fetchall()
        return [
            DictionaryEntry(
                canonical_value=r[0], frequency=r[1],
                created_at=r[2], last_used_at=r[3],
            )
            for r in rows
        ]

    def format_for_prompt(self, dict_name: str, max_items: int = 50) -> str:
        """Format top-N values for LLM prompt."""
        values = self.list_values(dict_name, sort_by="frequency")
        if not values:
            return "(Dictionary is empty — propose new values as needed)"
        return "\n".join(f"- {v}" for v in values[:max_items])

    def size(self, dict_name: str) -> int:
        """Number of canonical values in a dictionary."""
        self._validate_dict_name(dict_name)
        with self._connect() as conn:
            return conn.execute(f"SELECT COUNT(*) FROM dict_{dict_name}").fetchone()[0]

    # ----- Maintenance -----

    def prune_low_frequency(self, dict_name: str | None = None) -> int:
        """Remove values seen less than min_frequency times."""
        targets = [dict_name] if dict_name else [DICT_SUB_CATEGORY, DICT_ROOT_CAUSE]
        total = 0
        for dn in targets:
            self._validate_dict_name(dn)
            with self._lock, self._connect() as conn:
                cur = conn.execute(
                    f"DELETE FROM dict_{dn} WHERE frequency < ?",
                    (self.min_frequency,),
                )
                total += cur.rowcount
                conn.commit()
            self._cache_dirty[dn] = True
        if total > 0:
            log.info(f"Pruned {total} low-frequency entries")
        return total

    def stats(self) -> dict:
        result = {}
        for dn in (DICT_SUB_CATEGORY, DICT_ROOT_CAUSE):
            with self._connect() as conn:
                row = conn.execute(
                    f"SELECT COUNT(*), SUM(frequency), AVG(frequency), MAX(frequency) "
                    f"FROM dict_{dn}"
                ).fetchone()
            result[dn] = {
                "total_values": row[0] or 0,
                "total_usages": row[1] or 0,
                "avg_frequency": round(row[2] or 0.0, 2),
                "max_frequency": row[3] or 0,
            }
        return result

    def clear(self, dict_name: str | None = None) -> None:
        """Clear one or both dictionaries."""
        targets = [dict_name] if dict_name else [DICT_SUB_CATEGORY, DICT_ROOT_CAUSE]
        with self._lock, self._connect() as conn:
            for dn in targets:
                self._validate_dict_name(dn)
                conn.execute(f"DELETE FROM dict_{dn}")
                self._cache_dirty[dn] = True
            conn.commit()
        log.warning(f"Cleared dictionary: {targets}")

    # ----- Helpers -----

    @staticmethod
    def _clean_value(value: str) -> str:
        """Standardize: trim, collapse spaces, Title Case."""
        if not value:
            return ""
        cleaned = " ".join(value.split())
        cleaned = cleaned.title()
        # Fix common artifacts
        cleaned = cleaned.replace("'S", "'s").replace("'T", "'t")
        return cleaned

    @staticmethod
    def _validate_dict_name(dict_name: str) -> None:
        if dict_name not in (DICT_SUB_CATEGORY, DICT_ROOT_CAUSE):
            raise ValueError(
                f"Invalid dict_name: {dict_name}. "
                f"Use DICT_SUB_CATEGORY or DICT_ROOT_CAUSE."
            )


# ============================================================
# Quick test (requires sentence-transformers)
# ============================================================

if __name__ == "__main__":
    print("Testing Auto-Dictionary...\n")
    d = AutoDictionary()
    d.clear()

    r1 = d.resolve(DICT_SUB_CATEGORY, "Login Failure")
    print(f"Test 1 (new): '{r1.canonical_value}', is_new={r1.is_new}")

    r2 = d.resolve(DICT_SUB_CATEGORY, "LOGIN FAILURE")
    print(f"Test 2 (exact reuse): '{r2.canonical_value}', exact={r2.exact_match}")

    r3 = d.resolve(DICT_SUB_CATEGORY, "Login Failures")
    print(f"Test 3 (fuzzy): '{r3.canonical_value}', sim={r3.matched_similarity:.3f}")

    r4 = d.resolve(DICT_SUB_CATEGORY, "Document Upload Error")
    print(f"Test 4 (different): '{r4.canonical_value}', is_new={r4.is_new}")

    for rc in ("System Error", "User Mistake", "Network Timeout"):
        d.resolve(DICT_ROOT_CAUSE, rc)

    print(f"\nStats: {d.stats()}")
    print("\nFormatted for prompt:")
    print(d.format_for_prompt(DICT_SUB_CATEGORY))
    print("\n✅ Auto-Dictionary OK")

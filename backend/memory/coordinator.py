"""
Memory Coordinator — The single entry point to the three-tier memory system.

Handles routing:
1. Pattern Cache (Tier 1) — exact match → return immediately
2. Semantic Memory (Tier 2a) — very similar (>= 0.92) → return its classification
3. Semantic Memory (Tier 2b) — moderately similar (>= 0.75) → return as few-shot
4. Else → caller (LLM agents) handles from scratch

After LLM classifies a new case, coordinator writes back to all relevant tiers.

CRITICAL: This module does NOT compute confidence. It only stores/retrieves
classifications. Confidence computation is the job of Phase 4's ConfidenceScorer.
The semantic memory exposes embedding similarity to the scorer as one signal.
"""

from enum import Enum

from pydantic import BaseModel, Field

from backend.memory.dictionary import (
    DICT_ROOT_CAUSE,
    DICT_SUB_CATEGORY,
    AutoDictionary,
    ResolveResult,
)
from backend.memory.pattern_cache import CachedClassification, PatternCache
from backend.memory.semantic_memory import SemanticMatch, SemanticMemory
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Result types
# ============================================================

class MemoryTier(str, Enum):
    """Which tier responded (for routing + analytics)."""
    PATTERN_CACHE = "pattern_cache"        # Tier 1: exact hash match
    SEMANTIC_EXACT = "semantic_exact"      # Tier 2a: very high similarity
    SEMANTIC_FEW_SHOT = "semantic_few_shot"  # Tier 2b: moderate similarity
    LLM_REQUIRED = "llm_required"          # Cold path: no memory help


class FullClassification(BaseModel):
    """Complete classification of a single case (all 6 output columns)."""
    sector: str
    category: str
    sub_category: str
    root_cause: str
    closure: str

    # Composite confidence (from Phase 4 scorer)
    overall_confidence: float = 0.0
    confidence_breakdown: dict = Field(default_factory=dict)
    confidence_summary: str = ""  # The string that goes in "AI Confidence" column


class MemoryLookupResult(BaseModel):
    """Result of looking up a case across all memory tiers."""
    tier: MemoryTier
    classification: FullClassification | None = None
    few_shot_examples: list[SemanticMatch] = Field(default_factory=list)
    top_similarity: float = 0.0  # Used by confidence scorer

    @property
    def is_from_cache(self) -> bool:
        """True if memory provided a ready-to-use classification."""
        return self.tier in (MemoryTier.PATTERN_CACHE, MemoryTier.SEMANTIC_EXACT)

    @property
    def has_few_shot_examples(self) -> bool:
        """True if memory provided examples (but not a full answer)."""
        return self.tier == MemoryTier.SEMANTIC_FEW_SHOT


# ============================================================
# Coordinator
# ============================================================

class MemoryCoordinator:
    """The single facade for memory operations."""

    def __init__(self):
        log.info("Initializing memory coordinator...")
        self.cache = PatternCache()
        self.semantic = SemanticMemory()
        self.dictionary = AutoDictionary()
        log.info("✓ Memory coordinator ready (3 tiers)")

    # ----- READ path -----

    def lookup(self, case_text: str) -> MemoryLookupResult:
        """Look up a case across all tiers."""
        # Tier 1: Pattern Cache
        cached = self.cache.get(case_text)
        if cached is not None:
            log.debug("Memory hit: Pattern Cache")
            return MemoryLookupResult(
                tier=MemoryTier.PATTERN_CACHE,
                classification=FullClassification(
                    sector=cached.sector,
                    category=cached.category,
                    sub_category=cached.sub_category,
                    root_cause=cached.root_cause,
                    closure=cached.closure,
                    overall_confidence=cached.overall_confidence,
                    confidence_breakdown=cached.confidence_breakdown,
                    confidence_summary=cached.confidence_summary,
                ),
                top_similarity=1.0,  # Exact match
            )

        # Tier 2: Semantic Memory
        sem = self.semantic.lookup(case_text)

        # Tier 2a: exact-enough → use directly
        if sem.has_exact_match:
            log.debug(f"Memory hit: Semantic Exact (sim={sem.exact_match.similarity:.3f})")
            return MemoryLookupResult(
                tier=MemoryTier.SEMANTIC_EXACT,
                classification=FullClassification(
                    sector=sem.exact_match.sector,
                    category=sem.exact_match.category,
                    sub_category=sem.exact_match.sub_category,
                    root_cause=sem.exact_match.root_cause,
                    closure=sem.exact_match.closure,
                    overall_confidence=sem.exact_match.overall_confidence,
                ),
                top_similarity=sem.exact_match.similarity,
            )

        # Tier 2b: examples for LLM
        if sem.has_examples:
            log.debug(f"Memory hit: Few-shot ({len(sem.few_shot_examples)} examples)")
            return MemoryLookupResult(
                tier=MemoryTier.SEMANTIC_FEW_SHOT,
                few_shot_examples=sem.few_shot_examples,
                top_similarity=sem.few_shot_examples[0].similarity,
            )

        # Cold path
        log.debug("Memory miss: LLM required")
        return MemoryLookupResult(tier=MemoryTier.LLM_REQUIRED, top_similarity=0.0)

    # ----- WRITE path -----

    def remember(self, case_text: str, classification: FullClassification) -> None:
        """Write a new classification to all memory tiers."""
        self.cache.put(case_text, CachedClassification(
            sector=classification.sector,
            category=classification.category,
            sub_category=classification.sub_category,
            root_cause=classification.root_cause,
            closure=classification.closure,
            overall_confidence=classification.overall_confidence,
            confidence_breakdown=classification.confidence_breakdown,
            confidence_summary=classification.confidence_summary,
        ))

        self.semantic.add(
            text=case_text,
            sector=classification.sector,
            category=classification.category,
            sub_category=classification.sub_category,
            root_cause=classification.root_cause,
            closure=classification.closure,
            overall_confidence=classification.overall_confidence,
        )

    def remember_batch(self, items: list[tuple[str, FullClassification]]) -> None:
        """Bulk write."""
        if not items:
            return

        cache_items = [
            (text, CachedClassification(
                sector=cls.sector, category=cls.category,
                sub_category=cls.sub_category, root_cause=cls.root_cause,
                closure=cls.closure,
                overall_confidence=cls.overall_confidence,
                confidence_breakdown=cls.confidence_breakdown,
                confidence_summary=cls.confidence_summary,
            ))
            for text, cls in items
        ]
        self.cache.put_batch(cache_items)

        sem_items = [
            {
                "text": text,
                "sector": cls.sector, "category": cls.category,
                "sub_category": cls.sub_category, "root_cause": cls.root_cause,
                "closure": cls.closure,
                "overall_confidence": cls.overall_confidence,
            }
            for text, cls in items
        ]
        self.semantic.add_batch(sem_items)
        log.info(f"Remembered {len(items)} classifications")

    # ----- Dictionary helpers -----

    def resolve_sub_category(self, proposed: str) -> ResolveResult:
        return self.dictionary.resolve(DICT_SUB_CATEGORY, proposed)

    def resolve_root_cause(self, proposed: str) -> ResolveResult:
        return self.dictionary.resolve(DICT_ROOT_CAUSE, proposed)

    def get_sub_categories_for_prompt(self, max_items: int = 50) -> str:
        return self.dictionary.format_for_prompt(DICT_SUB_CATEGORY, max_items)

    def get_root_causes_for_prompt(self, max_items: int = 50) -> str:
        return self.dictionary.format_for_prompt(DICT_ROOT_CAUSE, max_items)

    def sub_category_size(self) -> int:
        return self.dictionary.size(DICT_SUB_CATEGORY)

    def root_cause_size(self) -> int:
        return self.dictionary.size(DICT_ROOT_CAUSE)

    # ----- Diagnostics -----

    def stats(self) -> dict:
        """Aggregate stats from all tiers."""
        return {
            "pattern_cache": self.cache.stats(),
            "semantic_memory": self.semantic.stats(),
            "dictionary": self.dictionary.stats(),
        }

    def clear_all(self) -> None:
        """Clear ALL memory tiers."""
        log.warning("Clearing ALL memory tiers")
        self.cache.clear()
        self.semantic.clear()
        self.dictionary.clear()


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    import json

    coord = MemoryCoordinator()
    coord.clear_all()

    case = "Customer cannot login to mobile app after password reset"
    cls = FullClassification(
        sector="Digital Government & e-Services",
        category="Authentication & Access",
        sub_category="Login Failure",
        root_cause="System Error",
        closure="Yes",
        overall_confidence=0.92,
        confidence_summary="92% [High]",
    )

    # Miss → Remember → Hit
    r1 = coord.lookup(case)
    assert r1.tier == MemoryTier.LLM_REQUIRED
    print("Test 1 (miss): ✓")

    coord.remember(case, cls)

    r2 = coord.lookup(case)
    assert r2.tier == MemoryTier.PATTERN_CACHE
    print("Test 2 (cache hit): ✓")

    # Similar case → semantic match
    r3 = coord.lookup("User unable to sign in after resetting their password")
    print(f"Test 3 (similar): tier={r3.tier.value}")

    # Dictionary
    r4 = coord.resolve_sub_category("Login Failed")
    print(f"Test 4 (dict): '{r4.canonical_value}' (new={r4.is_new})")

    print(f"\nStats:\n{json.dumps(coord.stats(), indent=2, default=str)}")
    print("\n✅ Memory Coordinator OK")

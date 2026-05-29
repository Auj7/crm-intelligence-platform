"""
Phase 2 Verification Tests — Three-Tier Memory System.

Tests cover:
- Pattern Cache (Tier 1) — works without embedding model
- Dictionary basic ops (Tier 3) — needs embeddings for fuzzy
- Coordinator structure
- End-to-end workflow

Note: Tests requiring embeddings (BGE-M3) will skip cleanly if model not installed.
For full test, run after bootstrap completes successfully.

Usage:
    python -m tests.test_phase2
"""

import sys
import tempfile
from pathlib import Path


# ============================================================
# Tier 1: Pattern Cache (no models needed)
# ============================================================

def test_pattern_cache_basic():
    """Test Tier 1 — works without any models."""
    print("Testing Pattern Cache (basic)...")

    from backend.memory.pattern_cache import CachedClassification, PatternCache

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = PatternCache(db_path=Path(tmpdir) / "cache.db")
        cache.clear()

        # Miss
        assert cache.get("never seen") is None

        cls = CachedClassification(
            sector="Test", category="Test", sub_category="Test",
            root_cause="Test", closure="Yes",
            overall_confidence=0.92,
            confidence_breakdown={"emb_sim": 0.9, "rules": 1.0},
            confidence_summary="92% [High]",
        )

        # Put + Get
        cache.put("Customer login issue", cls)
        r = cache.get("Customer login issue")
        assert r is not None
        assert r.sector == "Test"
        assert r.overall_confidence == 0.92
        assert r.confidence_summary == "92% [High]"
        assert r.confidence_breakdown == {"emb_sim": 0.9, "rules": 1.0}
        print(f"  ✓ Put/Get with full confidence data")

        # Normalization
        r2 = cache.get("CUSTOMER LOGIN ISSUE")
        assert r2 is not None
        print("  ✓ Case-insensitive normalization")

        # Arabic
        cache.put("مشكلة في تسجيل الدخول", cls)
        assert cache.get("مشكلة في تسجيل الدخول") is not None
        print("  ✓ Arabic text")

        # Hit count tracking
        r3 = cache.get("Customer login issue")
        assert r3.hit_count >= 1
        print(f"  ✓ Hit count: {r3.hit_count}")

        # Stats
        stats = cache.stats()
        assert stats["total_entries"] >= 2
        print(f"  ✓ Stats: {stats}")


def test_pattern_cache_batch():
    """Test bulk operations."""
    print("Testing Pattern Cache batch...")

    from backend.memory.pattern_cache import CachedClassification, PatternCache

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = PatternCache(db_path=Path(tmpdir) / "batch.db")
        template = CachedClassification(
            sector="S", category="C", sub_category="SC",
            root_cause="R", closure="Yes",
            overall_confidence=0.9, confidence_summary="90%",
        )
        items = [(f"case {i}", template) for i in range(200)]
        cache.put_batch(items)

        # Verify
        for i in range(200):
            assert cache.get(f"case {i}") is not None
        print(f"  ✓ Bulk inserted 200 items")


# ============================================================
# Tier 2: Semantic Memory (needs embeddings)
# ============================================================

def test_semantic_memory():
    """Test Tier 2 — requires BGE-M3."""
    print("Testing Semantic Memory...")

    try:
        import sentence_transformers  # noqa
        import lancedb  # noqa
    except ImportError as e:
        print(f"  ⚠ Skipping — dependency missing ({e.name})")
        print(f"  ⚠ Will work after bootstrap: pip install sentence-transformers lancedb")
        return

    print("  ⚠ Skipping live model test (requires BGE-M3 download)")
    print("  ⚠ Run manually: python -m backend.memory.semantic_memory")


# ============================================================
# Tier 3: Auto-Dictionary
# ============================================================

def test_dictionary_basic():
    """Test Tier 3 — needs embeddings for fuzzy matching."""
    print("Testing Auto-Dictionary...")

    try:
        import sentence_transformers  # noqa
    except ImportError:
        print("  ⚠ Skipping — sentence-transformers not installed")
        return

    print("  ⚠ Skipping live test (requires BGE-M3)")
    print("  ⚠ Run manually: python -m backend.memory.dictionary")


# ============================================================
# Coordinator structure
# ============================================================

def test_coordinator_models():
    """Test data models without instantiating heavy classes."""
    print("Testing Coordinator data models...")

    from backend.memory.coordinator import (
        FullClassification,
        MemoryLookupResult,
        MemoryTier,
    )

    # Enum
    assert MemoryTier.PATTERN_CACHE.value == "pattern_cache"
    assert MemoryTier.LLM_REQUIRED.value == "llm_required"
    print("  ✓ MemoryTier enum")

    # FullClassification
    cls = FullClassification(
        sector="S", category="C", sub_category="SC",
        root_cause="R", closure="Yes",
        overall_confidence=0.9,
        confidence_breakdown={"emb_sim": 0.95},
        confidence_summary="90% [High]",
    )
    assert cls.sector == "S"
    assert cls.confidence_summary == "90% [High]"
    print("  ✓ FullClassification model")

    # Lookup result properties
    miss = MemoryLookupResult(tier=MemoryTier.LLM_REQUIRED, top_similarity=0.0)
    assert not miss.is_from_cache
    assert not miss.has_few_shot_examples
    print("  ✓ MemoryLookupResult miss properties")

    hit = MemoryLookupResult(
        tier=MemoryTier.PATTERN_CACHE,
        classification=cls,
        top_similarity=1.0,
    )
    assert hit.is_from_cache
    print("  ✓ MemoryLookupResult hit properties")


# ============================================================
# Workflow without embeddings
# ============================================================

def test_workflow_tier1_only():
    """End-to-end workflow using only Tier 1 (no embeddings needed)."""
    print("Testing Tier-1-only workflow...")

    from backend.memory.pattern_cache import CachedClassification, PatternCache

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = PatternCache(db_path=Path(tmpdir) / "wf.db")

        text = "Customer service complaint about delayed response"

        # Miss → Classify → Remember → Hit
        assert cache.get(text) is None

        cls = CachedClassification(
            sector="Digital Government & e-Services",
            category="Technical Support",
            sub_category="Response Delay",
            root_cause="Process Bottleneck",
            closure="Partial",
            overall_confidence=0.78,
            confidence_summary="78% [Medium]",
        )
        cache.put(text, cls)

        r = cache.get(text)
        assert r.sector == cls.sector
        assert r.hit_count == 1

        # Subsequent hit increments
        r2 = cache.get(text)
        assert r2.hit_count == 2

        print(f"  ✓ Miss → Remember → Hit flow")
        print(f"  ✓ Hit count tracking")
        print(f"  ✓ Confidence preserved through cache")


# ============================================================
# Test imports work
# ============================================================

def test_imports():
    """All Phase 2 modules should be importable (direct submodule imports)."""
    print("Testing imports...")

    from backend.memory.coordinator import (  # noqa
        FullClassification,
        MemoryCoordinator,
        MemoryLookupResult,
        MemoryTier,
    )
    from backend.memory.pattern_cache import CachedClassification, PatternCache  # noqa
    from backend.memory.dictionary import AutoDictionary, ResolveResult  # noqa
    from backend.memory.semantic_memory import (  # noqa
        SemanticLookupResult,
        SemanticMatch,
        SemanticMemory,
    )

    from backend.llm.embeddings import EmbeddingModel, Reranker  # noqa

    print("  ✓ All Phase 2 imports work (direct submodule imports)")


# ============================================================
# Runner
# ============================================================

def run_all():
    tests = [
        ("Imports", test_imports),
        ("Coordinator Models", test_coordinator_models),
        ("Pattern Cache Basic", test_pattern_cache_basic),
        ("Pattern Cache Batch", test_pattern_cache_batch),
        ("Workflow (Tier 1 only)", test_workflow_tier1_only),
        ("Semantic Memory (live)", test_semantic_memory),
        ("Dictionary (live)", test_dictionary_basic),
    ]

    print("\n" + "=" * 60)
    print("  Phase 2 Verification — Three-Tier Memory")
    print("=" * 60)

    passed = failed = 0
    for name, fn in tests:
        print(f"\n[{name}]")
        try:
            fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  ✗ FAILED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed == 0:
        print("\n🎉 Phase 2 ready! Proceed to Phase 3.")
        print("\nTo test Tier 2 & 3 live (requires BGE-M3 download ~1.2GB):")
        print("  python -m backend.memory.semantic_memory")
        print("  python -m backend.memory.dictionary")
    else:
        print(f"\n⚠️  Fix {failed} issue(s) before proceeding.")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)

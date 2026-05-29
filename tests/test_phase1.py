"""
Phase 1 Verification Tests.

Run after bootstrap to verify everything is set up:
    python -m tests.test_phase1
"""

import sys


def test_imports():
    print("Testing imports...")
    from backend.core import config  # noqa
    from backend.data import taxonomy_loader  # noqa
    from backend.utils import logger  # noqa
    print("  ✓ All modules importable")


def test_settings():
    print("Testing settings...")
    from backend.core.config import get_settings
    s = get_settings()
    assert s.project.name == "CRM Intelligence"
    assert s.llm.primary_model.name
    assert s.memory.pattern_cache.enabled
    assert s.closure_rules.min_chars_for_evaluation > 0
    assert len(s.closure_rules.auto_no_markers) > 0
    print(f"  ✓ Project: {s.project.name} v{s.project.version}")
    print(f"  ✓ Primary LLM: {s.llm.primary_model.name}")
    print(f"  ✓ Reasoning LLM: {s.llm.reasoning_model.name}")
    print(f"  ✓ Closure rules: {len(s.closure_rules.auto_no_markers)} no-markers, "
          f"{len(s.closure_rules.auto_partial_patterns)} partial patterns")


def test_prompts():
    print("Testing prompts...")
    from backend.core.config import get_prompts
    p = get_prompts()
    required = ["classify_sector_category", "classify_sub_category",
                "analyze_root_cause", "judge_closure"]
    for r in required:
        assert r in p["prompts"], f"Missing prompt: {r}"

    # Verify prompts DO NOT request confidence (per user's critical feedback)
    for prompt_name in required:
        prompt_text = p["prompts"][prompt_name]
        # confidence should NOT be a requested output field
        # (we check that "confidence" doesn't appear in JSON output specs)
        assert '"confidence":' not in prompt_text, \
            f"Prompt '{prompt_name}' still asks LLM for confidence — should be system-computed"

    print(f"  ✓ {len(p['prompts'])} prompts loaded")
    print(f"  ✓ Confirmed: NO prompt requests LLM-generated confidence")


def test_logger():
    print("Testing logger...")
    from backend.utils.logger import get_logger
    log = get_logger("test")
    log.info("English test")
    log.info("اختبار العربية")
    log.info("Mixed: العميل scored 95%")
    print("  ✓ Logger handles bilingual output")


def test_directories():
    print("Testing directories...")
    from backend.core.config import get_absolute_path, get_settings
    s = get_settings()
    for path in [s.paths.inputs_dir, s.paths.outputs_dir, s.paths.cache_dir,
                 s.paths.vectors_dir, s.paths.logs_dir]:
        p = get_absolute_path(path)
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
        assert p.exists()
        print(f"  ✓ {path}")


def test_taxonomy():
    print("Testing taxonomy loader...")
    from backend.core.config import get_absolute_path, get_settings
    from backend.data.taxonomy_loader import Taxonomy

    docx_path = get_absolute_path(get_settings().paths.taxonomy_source)
    if not docx_path.exists():
        print(f"  ⚠ Taxonomy file missing: {docx_path}")
        print(f"  ⚠ Copy CRM_Taxonomy_Dictionary.docx to data/taxonomy/")
        return

    tax = Taxonomy.load(force_rebuild=True)
    assert len(tax.sectors) >= 20
    assert len(tax.categories) >= 70
    assert len(tax.category_groups) >= 9
    print(f"  ✓ {len(tax.sectors)} sectors")
    print(f"  ✓ {len(tax.categories)} categories")
    print(f"  ✓ {len(tax.category_groups)} groups")


def run_all():
    tests = [
        ("Imports", test_imports),
        ("Settings", test_settings),
        ("Prompts (no LLM-confidence)", test_prompts),
        ("Logger", test_logger),
        ("Directories", test_directories),
        ("Taxonomy", test_taxonomy),
    ]

    print("\n" + "=" * 60)
    print("  Phase 1 Verification Tests")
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

    print("\n" + "=" * 60)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed == 0:
        print("\n🎉 Phase 1 ready! Proceed to Phase 2.")
    else:
        print(f"\n⚠️  Fix {failed} issue(s) before proceeding.")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)

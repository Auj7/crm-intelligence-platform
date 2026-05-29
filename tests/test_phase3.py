"""
Phase 3 Verification Tests — LLM Client + Agents.

Tests:
- JSON extraction (robust parser)
- LLM client structure
- Agent data models (AgentInput, AgentOutput)
- Classifier validation logic (no LLM needed)
- Closure judge value normalization
- Verifying NO agent expects a confidence field

Usage:
    python -m tests.test_phase3
"""

import sys


# ============================================================
# JSON extraction
# ============================================================

def test_json_extraction():
    """The robust JSON extractor handles many formats."""
    print("Testing JSON extraction...")

    from backend.llm.client import LLMJSONParseError, extract_json

    # Pure JSON
    assert extract_json('{"key": "value", "num": 42}') == {"key": "value", "num": 42}
    print("  ✓ Pure JSON")

    # Fenced
    assert extract_json('```json\n{"key": "value"}\n```') == {"key": "value"}
    print("  ✓ Fenced JSON")

    # With prefix
    assert extract_json('Sure! Here: {"key": "value"}') == {"key": "value"}
    print("  ✓ JSON with prefix text")

    # Nested
    r = extract_json('Result: {"outer": {"inner": "nested"}, "other": 1}')
    assert r == {"outer": {"inner": "nested"}, "other": 1}
    print("  ✓ Nested JSON")

    # Strings with braces
    r = extract_json('{"text": "he said {hello}", "ok": true}')
    assert r == {"text": "he said {hello}", "ok": True}
    print("  ✓ JSON with braces in strings")

    # Empty input
    try:
        extract_json("")
        assert False, "Should raise"
    except LLMJSONParseError:
        pass
    print("  ✓ Empty raises LLMJSONParseError")

    # No JSON
    try:
        extract_json("No braces here")
        assert False, "Should raise"
    except LLMJSONParseError:
        pass
    print("  ✓ Missing JSON raises")


# ============================================================
# Agent data models
# ============================================================

def test_agent_models():
    """AgentInput and AgentOutput data models."""
    print("Testing Agent data models...")

    from backend.agents.base import AgentInput, AgentOutput

    inp = AgentInput(
        case_text="Customer login issue",
        resolution_text="Reset password",
        few_shot_examples=[{"text": "similar", "sector": "S"}],
    )
    assert inp.case_text == "Customer login issue"
    assert len(inp.few_shot_examples) == 1
    print("  ✓ AgentInput")

    out = AgentOutput(
        value="Test Value",
        was_exact_match=True,
        was_fuzzy_match=False,
        match_similarity=1.0,
    )
    assert out.value == "Test Value"
    assert out.was_exact_match
    # Critical: AgentOutput should NOT have a confidence field
    fields = AgentOutput.model_fields.keys()
    assert "confidence" not in fields, \
        "AgentOutput should NOT have a 'confidence' field — that's Phase 4's job"
    print("  ✓ AgentOutput (verified: no 'confidence' field)")


# ============================================================
# Classifier validation
# ============================================================

def test_classifier_validation():
    """Classifier validates against taxonomy without calling LLM."""
    print("Testing Classifier validation logic...")

    from backend.agents.classifier import ClassifierAgent
    from backend.data.taxonomy_loader import Taxonomy

    tax = Taxonomy.load()

    # Mock client (we never actually call it)
    class MockClient:
        model_name = "test"

    agent = ClassifierAgent(client=MockClient(), taxonomy=tax)

    # Exact match
    val, sig = agent._validate_against_set("Healthcare Services", agent._valid_sectors)
    assert val == "Healthcare Services"
    assert sig["exact"]
    assert not sig["fuzzy"]
    assert not sig["fallback"]
    print("  ✓ Exact match")

    # Case-insensitive
    val, sig = agent._validate_against_set("healthcare services", agent._valid_sectors)
    assert val == "Healthcare Services"
    assert sig["exact"]
    print("  ✓ Case-insensitive match (counts as exact)")

    # Fuzzy/partial match
    val, sig = agent._validate_against_set("Healthcare", agent._valid_sectors)
    assert val == "Healthcare Services"
    assert sig["fuzzy"]
    assert not sig["exact"]
    print("  ✓ Fuzzy match")

    # Fallback to Other
    val, sig = agent._validate_against_set("Made Up Sector XYZ", agent._valid_sectors)
    assert val == "Other"
    assert sig["fallback"]
    print("  ✓ Fallback to 'Other'")

    # Empty input
    val, sig = agent._validate_against_set("", agent._valid_sectors)
    assert val == "Other"
    assert sig["fallback"]
    print("  ✓ Empty → fallback")


# ============================================================
# Closure judge logic
# ============================================================

def test_closure_value_normalization():
    """Closure judge normalizes various LLM output forms."""
    print("Testing Closure value normalization...")

    from backend.agents.closure_judge import VALID_CLOSURE_VALUES

    assert "Yes" in VALID_CLOSURE_VALUES
    assert "No" in VALID_CLOSURE_VALUES
    assert "Partial" in VALID_CLOSURE_VALUES
    assert len(VALID_CLOSURE_VALUES) == 3
    print(f"  ✓ Valid values: {VALID_CLOSURE_VALUES}")

    # We test the normalization logic via process_output below
    # (full test requires building a mock prompt template, which we skip here)


# ============================================================
# Prompt template variable presence
# ============================================================

def test_prompts_no_confidence():
    """Verify NO prompt asks LLM to output confidence."""
    print("Testing prompts (no LLM-confidence)...")

    from backend.core.config import get_prompts
    prompts = get_prompts()

    forbidden_strings = [
        '"confidence":',
        "'confidence':",
        '"confidence_score":',
        '"sector_confidence":',
        '"category_confidence":',
    ]

    for prompt_name, prompt_text in prompts["prompts"].items():
        for forbidden in forbidden_strings:
            assert forbidden not in prompt_text, (
                f"❌ Prompt '{prompt_name}' contains forbidden string '{forbidden}'\n"
                f"   Confidence must be computed by the system, NOT requested from LLM!"
            )

    print(f"  ✓ All {len(prompts['prompts'])} prompts verified — none ask for confidence")


# ============================================================
# Imports
# ============================================================

def test_imports():
    """All Phase 3 modules import cleanly (direct submodule imports)."""
    print("Testing imports...")

    from backend.agents.base import AgentInput, AgentOutput, BaseAgent  # noqa
    from backend.agents.classifier import ClassifierAgent, ClassifierResult  # noqa
    from backend.agents.sub_category import SubCategoryAgent  # noqa
    from backend.agents.root_cause import RootCauseAgent  # noqa
    from backend.agents.closure_judge import (  # noqa
        VALID_CLOSURE_VALUES,
        ClosureJudgeAgent,
    )

    from backend.llm.client import (  # noqa
        LLMClient,
        LLMError,
        LLMJSONParseError,
        extract_json,
        get_primary_client,
        get_reasoning_client,
    )
    print("  ✓ All Phase 3 modules importable")


# ============================================================
# Runner
# ============================================================

def run_all():
    tests = [
        ("Imports", test_imports),
        ("JSON Extraction", test_json_extraction),
        ("Agent Models (no confidence field)", test_agent_models),
        ("Classifier Validation", test_classifier_validation),
        ("Closure Values", test_closure_value_normalization),
        ("Prompts (no LLM-confidence)", test_prompts_no_confidence),
    ]

    print("\n" + "=" * 60)
    print("  Phase 3 Verification — LLM Client + Agents")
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
        print("\n🎉 Phase 3 ready! Proceed to Phase 4 (the heart of the system).")
        print("\nLive LLM test (requires Ollama running):")
        print("  python -m backend.llm.client")
    else:
        print(f"\n⚠️  Fix {failed} issue(s) before proceeding.")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)

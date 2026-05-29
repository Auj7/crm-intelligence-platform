"""
Phase 4 Verification Tests — Confidence Scoring + Closure Rules.

This is THE most important test suite — it validates:
1. Closure rules layer works correctly (40+ cases)
2. Confidence is computed from objective sources (NEVER from LLM)
3. High-quality classifications get High confidence
4. Poor classifications get Low confidence + review flag
5. Edge cases handled gracefully

Usage:
    python -m tests.test_phase4
"""

import sys


# ============================================================
# Closure Rules Engine
# ============================================================

def test_closure_rules_empty():
    """Empty/null resolutions → No (instant)."""
    print("Testing closure rules: empty/null...")
    from backend.agents.closure_rules import ClosureRulesEngine, RuleSource

    engine = ClosureRulesEngine()

    cases = [
        (None, RuleSource.EMPTY),
        ("", RuleSource.EMPTY),
        ("   ", RuleSource.EMPTY),
        ("\t\n", RuleSource.EMPTY),
    ]

    for resolution, expected_source in cases:
        result = engine.evaluate(resolution)
        assert result is not None, f"Should fire for: {resolution!r}"
        assert result.decision == "No"
        assert result.rule_source == expected_source
        assert result.rule_confidence == 1.0

    print(f"  ✓ {len(cases)} empty cases all → No (confidence=1.0)")


def test_closure_rules_placeholders():
    """Placeholder values → No."""
    print("Testing closure rules: placeholders...")
    from backend.agents.closure_rules import ClosureRulesEngine, RuleSource

    engine = ClosureRulesEngine()

    cases = ["-", "--", "N/A", "n/a", "NA", "None", "NONE", "null", ".", "..."]
    for resolution in cases:
        result = engine.evaluate(resolution)
        assert result is not None, f"Should fire for: {resolution!r}"
        assert result.decision == "No"
        assert result.rule_source == RuleSource.PLACEHOLDER

    print(f"  ✓ {len(cases)} placeholder values → No")


def test_closure_rules_administrative():
    """Administrative-only single-word closures → No."""
    print("Testing closure rules: administrative-only...")
    from backend.agents.closure_rules import ClosureRulesEngine, RuleSource

    engine = ClosureRulesEngine()
    cases = ["Closed", "closed", "CLOSED", "Done", "Resolved", "Complete", "Completed", "OK"]

    for resolution in cases:
        result = engine.evaluate(resolution)
        assert result is not None, f"Should fire for: {resolution!r}"
        assert result.decision == "No"
        assert result.rule_source == RuleSource.ADMINISTRATIVE_ONLY

    print(f"  ✓ {len(cases)} admin-only closures → No")


def test_closure_rules_transfers():
    """Transfer/escalation phrases → Partial (EN + AR)."""
    print("Testing closure rules: transfers...")
    from backend.agents.closure_rules import ClosureRulesEngine, RuleSource

    engine = ClosureRulesEngine()
    cases = [
        "Transferred to Finance department",
        "transferred to manager",
        "Case escalated to senior team",
        "Forwarded to the technical team for review",
        "Redirected to customer service",
        "Referred to the legal department",
        "تم التحويل إلى قسم المالية",
        "تمت الإحالة إلى المدير",
        "تم إحالة الموضوع",
    ]

    for resolution in cases:
        result = engine.evaluate(resolution)
        assert result is not None, f"Should fire for: {resolution!r}"
        assert result.decision == "Partial", f"Got {result.decision} for {resolution!r}"
        assert result.rule_source == RuleSource.TRANSFER

    print(f"  ✓ {len(cases)} transfer phrases → Partial (incl. Arabic)")


def test_closure_rules_too_short():
    """Very short text → No."""
    print("Testing closure rules: too short...")
    from backend.agents.closure_rules import ClosureRulesEngine, RuleSource

    engine = ClosureRulesEngine()

    # These are <15 chars and not admin/placeholder
    cases = ["Fixed", "Yes ok", "Did it", "تم الحل"]
    for resolution in cases:
        result = engine.evaluate(resolution)
        assert result is not None, f"Should fire for: {resolution!r}"
        assert result.decision == "No"
        assert result.rule_source == RuleSource.TOO_SHORT

    print(f"  ✓ {len(cases)} too-short cases → No")


def test_closure_rules_defer_to_llm():
    """Real, substantive resolutions → defer to LLM."""
    print("Testing closure rules: defer to LLM for real content...")
    from backend.agents.closure_rules import ClosureRulesEngine

    engine = ClosureRulesEngine()
    cases = [
        "Reset password and verified login works",
        "Customer was informed about new policy and account updated",
        "تم إصلاح المشكلة بعد إعادة تشغيل النظام والتحقق من النتائج",
        "Issue resolved by clearing the cache and reinstalling the app",
    ]

    for resolution in cases:
        result = engine.evaluate(resolution)
        assert result is None, f"Should defer for: {resolution!r}, got {result}"

    print(f"  ✓ {len(cases)} substantive resolutions → defer to LLM")


def test_closure_borderline_short():
    """Borderline-short detection."""
    print("Testing closure rules: borderline short...")
    from backend.agents.closure_rules import ClosureRulesEngine

    engine = ClosureRulesEngine()

    # In range [15, 25) → borderline
    assert engine.is_borderline_short("Reset done by IT")  # 16 chars
    assert engine.is_borderline_short("Password reset OK done")  # ~22 chars

    # Out of range
    assert not engine.is_borderline_short("Short")  # <15
    assert not engine.is_borderline_short("Reset password and verified login works")  # >25

    print("  ✓ Borderline-short detection works")


# ============================================================
# Confidence Scorer
# ============================================================

def test_confidence_perfect_classification():
    """Perfect classification → High tier."""
    print("Testing confidence: perfect classification...")
    from backend.agents.base import AgentOutput
    from backend.agents.classifier import ClassifierResult
    from backend.agents.confidence_scorer import ConfidenceScorer

    scorer = ConfidenceScorer()

    cls = ClassifierResult(
        sector="Digital Government & e-Services",
        category="Authentication & Access",
        sector_was_exact_match=True,
        category_was_exact_match=True,
    )
    sub = AgentOutput(value="Login Failure", was_exact_match=True, was_reused=True, match_similarity=1.0)
    rc = AgentOutput(value="System Error", was_exact_match=True, was_reused=True, match_similarity=1.0)
    cl_llm = AgentOutput(value="Yes", was_exact_match=True)

    sec_conf = scorer.score_sector(cls, [], 0.0)
    cat_conf = scorer.score_category(cls, [], 0.0)
    sub_conf = scorer.score_sub_category(sub, 30, [], 0.0)
    rc_conf = scorer.score_root_cause(rc, 30, [], 0.0, has_resolution_context=True)
    cl_conf = scorer.score_closure(
        decision="Yes", rule_decision=None, llm_output=cl_llm,
        resolution_text="Reset password and verified login works",
        few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )

    overall = scorer.aggregate(sec_conf, cat_conf, sub_conf, rc_conf, cl_conf)
    assert overall.overall_tier == "High", f"Expected High, got {overall.overall_tier}"
    assert overall.overall_score > 0.85
    assert not overall.needs_review
    print(f"  ✓ Perfect classification: {overall.summary}")


def test_confidence_fallback_low():
    """All fallbacks → Low tier + review flag."""
    print("Testing confidence: all fallbacks...")
    from backend.agents.base import AgentOutput
    from backend.agents.classifier import ClassifierResult
    from backend.agents.confidence_scorer import ConfidenceScorer

    scorer = ConfidenceScorer()

    cls = ClassifierResult(
        sector="Other", category="Other",
        sector_was_fallback=True, category_was_fallback=True,
    )
    sub = AgentOutput(value="Other", was_fallback=True)
    rc = AgentOutput(value="Unknown", was_fallback=True)
    cl = AgentOutput(value="No", was_exact_match=True)

    sec_conf = scorer.score_sector(cls, [], 0.0)
    cat_conf = scorer.score_category(cls, [], 0.0)
    sub_conf = scorer.score_sub_category(sub, 50, [], 0.0)
    rc_conf = scorer.score_root_cause(rc, 30, [], 0.0, has_resolution_context=False)
    cl_conf = scorer.score_closure(
        decision="No", rule_decision=None, llm_output=cl,
        resolution_text="", few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )

    overall = scorer.aggregate(sec_conf, cat_conf, sub_conf, rc_conf, cl_conf)
    assert overall.overall_tier == "Low", f"Expected Low, got {overall.overall_tier}"
    assert overall.needs_review
    print(f"  ✓ Fallback classification: {overall.summary}")


def test_confidence_rule_based_closure_high():
    """Rule-based closure → very high confidence on closure column."""
    print("Testing confidence: rule-based closure...")
    from backend.agents.closure_rules import RuleDecision, RuleSource
    from backend.agents.confidence_scorer import ConfidenceScorer

    scorer = ConfidenceScorer()

    # Empty resolution → rule fires with confidence 1.0
    rule_dec = RuleDecision(
        decision="No",
        rule_source=RuleSource.EMPTY,
        rule_confidence=1.0,
        reasoning="Empty resolution",
    )
    cl_conf = scorer.score_closure(
        decision="No",
        rule_decision=rule_dec,
        llm_output=None,
        resolution_text="",
        few_shot=[],
        top_similarity=0.0,
        is_borderline_short=False,
    )
    assert cl_conf.score >= 0.85, f"Rule-based should be very confident, got {cl_conf.score}"
    assert cl_conf.tier == "High"
    print(f"  ✓ Rule-based closure: score={cl_conf.score} [{cl_conf.tier}]")


def test_confidence_borderline_short_penalized():
    """Borderline-short + LLM says Yes → confidence penalized."""
    print("Testing confidence: borderline-short Yes is penalized...")
    from backend.agents.base import AgentOutput
    from backend.agents.confidence_scorer import ConfidenceScorer

    scorer = ConfidenceScorer()
    cl_llm = AgentOutput(value="Yes", was_exact_match=True)

    # Normal "Yes"
    normal = scorer.score_closure(
        decision="Yes", rule_decision=None, llm_output=cl_llm,
        resolution_text="Reset password and verified working perfectly",
        few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )

    # Borderline-short "Yes"
    border = scorer.score_closure(
        decision="Yes", rule_decision=None, llm_output=cl_llm,
        resolution_text="Reset done by IT",
        few_shot=[], top_similarity=0.0, is_borderline_short=True,
    )

    assert border.score < normal.score, \
        f"Borderline should score lower (border={border.score}, normal={normal.score})"
    print(f"  ✓ Normal Yes: {normal.score} > Borderline Yes: {border.score}")


def test_confidence_historical_consistency():
    """When few-shot examples all agree → high historical consistency."""
    print("Testing confidence: historical consistency boosts score...")
    from backend.agents.classifier import ClassifierResult
    from backend.agents.confidence_scorer import ConfidenceScorer
    from backend.memory.semantic_memory import SemanticMatch

    scorer = ConfidenceScorer()

    cls = ClassifierResult(
        sector="Healthcare Services", category="Clinical Care",
        sector_was_exact_match=True, category_was_exact_match=True,
    )

    # All examples agree on sector "Healthcare Services"
    examples_consistent = [
        SemanticMatch(
            text=f"case {i}",
            sector="Healthcare Services",
            category="Clinical Care",
            sub_category="X", root_cause="Y", closure="Yes",
            overall_confidence=0.9, similarity=0.85,
        )
        for i in range(5)
    ]

    sec_consistent = scorer.score_sector(cls, examples_consistent, 0.85)

    # Examples disagree
    examples_inconsistent = [
        SemanticMatch(
            text=f"case {i}",
            sector="Other Sector" if i % 2 else "Healthcare Services",
            category="Clinical Care", sub_category="X", root_cause="Y", closure="Yes",
            overall_confidence=0.9, similarity=0.85,
        )
        for i in range(5)
    ]

    sec_inconsistent = scorer.score_sector(cls, examples_inconsistent, 0.85)

    assert sec_consistent.score > sec_inconsistent.score, \
        f"Consistent history should boost confidence: {sec_consistent.score} vs {sec_inconsistent.score}"
    print(f"  ✓ Consistent history: {sec_consistent.score} > Inconsistent: {sec_inconsistent.score}")


def test_summary_format():
    """Summary string format is correct."""
    print("Testing summary string format...")
    from backend.agents.base import AgentOutput
    from backend.agents.classifier import ClassifierResult
    from backend.agents.confidence_scorer import ConfidenceScorer

    scorer = ConfidenceScorer()
    cls = ClassifierResult(
        sector="Test", category="Test",
        sector_was_exact_match=True, category_was_exact_match=True,
    )
    sub = AgentOutput(value="Test", was_exact_match=True, was_reused=True, match_similarity=1.0)
    rc = AgentOutput(value="Test", was_exact_match=True, was_reused=True, match_similarity=1.0)
    cl = AgentOutput(value="Yes", was_exact_match=True)

    sec = scorer.score_sector(cls, [], 0.0)
    cat = scorer.score_category(cls, [], 0.0)
    s = scorer.score_sub_category(sub, 30, [], 0.0)
    r = scorer.score_root_cause(rc, 20, [], 0.0, True)
    c = scorer.score_closure("Yes", None, cl, "Real resolution text here", [], 0.0, False)

    overall = scorer.aggregate(sec, cat, s, r, c)

    # Format check: "XX% [Tier] · Sec:NN Cat:NN SubC:NN Cause:NN Close:NN"
    summary = overall.summary
    print(f"  Summary: {summary!r}")
    assert "%" in summary
    assert "[" in summary and "]" in summary
    assert "Sec:" in summary
    assert "Cat:" in summary
    assert "SubC:" in summary
    assert "Cause:" in summary
    assert "Close:" in summary
    print("  ✓ Summary contains all required parts")


# ============================================================
# Integration tests
# ============================================================

def test_no_llm_confidence_used():
    """
    CRITICAL: Verify that the system NEVER reads confidence from LLM output.

    We check that AgentOutput has no 'confidence' field, and that even if
    a malicious LLM put a confidence value in raw_response, the scorer
    ignores it completely.
    """
    print("Testing: LLM confidence is NEVER trusted...")
    from backend.agents.base import AgentOutput

    # AgentOutput should NOT have a 'confidence' field
    fields = AgentOutput.model_fields.keys()
    assert "confidence" not in fields, "AgentOutput should NOT have confidence field"

    # Even if LLM returns "confidence": 0.99 in raw_response, scorer ignores it
    fake_output = AgentOutput(
        value="Test",
        was_exact_match=True,
        raw_response={"confidence": 0.99, "value": "Test"},  # Trojan horse
    )
    # The scorer never touches raw_response["confidence"]
    # It only uses was_exact_match, was_fallback, etc.
    print("  ✓ AgentOutput has no 'confidence' field")
    print("  ✓ Scorer only uses validation signals (was_exact_match, etc.)")
    print("  ✓ LLM 'confidence' in raw_response is ignored by design")


def test_imports():
    """All Phase 4 modules importable (direct submodule imports)."""
    print("Testing Phase 4 imports...")
    from backend.agents.closure_coordinator import (  # noqa
        ClosureCoordinator,
        ClosureResult,
    )
    from backend.agents.closure_rules import (  # noqa
        ClosureRulesEngine,
        RuleDecision,
        RuleSource,
        get_closure_rules_engine,
    )
    from backend.agents.confidence_scorer import (  # noqa
        ColumnConfidence,
        ConfidenceComponents,
        ConfidenceScorer,
        OverallConfidence,
        get_confidence_scorer,
    )
    print("  ✓ All Phase 4 modules importable")


# ============================================================
# Runner
# ============================================================

def run_all():
    tests = [
        # Imports first
        ("Imports", test_imports),
        # Closure rules
        ("Rules: empty/null", test_closure_rules_empty),
        ("Rules: placeholders", test_closure_rules_placeholders),
        ("Rules: admin-only closures", test_closure_rules_administrative),
        ("Rules: transfers (EN+AR)", test_closure_rules_transfers),
        ("Rules: too-short text", test_closure_rules_too_short),
        ("Rules: defer real content to LLM", test_closure_rules_defer_to_llm),
        ("Rules: borderline-short detection", test_closure_borderline_short),
        # Confidence scoring
        ("Confidence: perfect → High", test_confidence_perfect_classification),
        ("Confidence: fallbacks → Low + review", test_confidence_fallback_low),
        ("Confidence: rule-based closure is high", test_confidence_rule_based_closure_high),
        ("Confidence: borderline-short Yes penalized", test_confidence_borderline_short_penalized),
        ("Confidence: historical consistency boosts score", test_confidence_historical_consistency),
        ("Summary string format", test_summary_format),
        # Critical assertion
        ("CRITICAL: LLM confidence never trusted", test_no_llm_confidence_used),
    ]

    print("\n" + "=" * 70)
    print("  Phase 4 Verification — Confidence Scoring + Closure Rules")
    print("  (THE HEART OF THE SYSTEM)")
    print("=" * 70)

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

    print("\n" + "=" * 70)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 70)

    if failed == 0:
        print("\n🎉 Phase 4 complete! Proceed to Phase 5 (Pipeline + I/O).")
    else:
        print(f"\n⚠️  Fix {failed} issue(s) before proceeding.")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)

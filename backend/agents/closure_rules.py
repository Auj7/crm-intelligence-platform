"""
Closure Rules Engine — Rule-based layer BEFORE the LLM.

CRITICAL DESIGN PRINCIPLE (per user feedback):
"Closure Sufficiency تحتاج Rule-based layer فوق الـ LLM.
 لا تجعل الـ LLM يحكم كل شيء وحده."

This engine handles the OBVIOUS cases without calling the LLM:
  - Empty/whitespace/placeholders → "No" (instant, 100% confident)
  - Too-short text → "No" (high confidence)
  - "Transferred to X" / "تم التحويل" → "Partial" (instant)
  - Single-word closures (e.g., "Closed", "Done") → "No" (administrative-only)

Only AMBIGUOUS cases reach the LLM. Benefits:
- ~40-60% of cases decided without LLM call (typical CRM data)
- Deterministic results for clear cases (no LLM variance)
- Faster overall processing
- Higher accuracy on obvious cases (rules don't hallucinate)
"""

import re
from enum import Enum
from functools import lru_cache

from pydantic import BaseModel

from backend.core.config import get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Data Models
# ============================================================

class RuleSource(str, Enum):
    """Which rule fired (for analytics + confidence scoring)."""
    EMPTY = "empty"
    PLACEHOLDER = "placeholder"
    TOO_SHORT = "too_short"
    ADMINISTRATIVE_ONLY = "admin_only"
    TRANSFER = "transfer"
    NO_RULE_FIRED = "no_rule_fired"


class RuleDecision(BaseModel):
    """A rule-based closure decision."""
    decision: str                  # "Yes" | "No" | "Partial"
    rule_source: RuleSource
    rule_confidence: float         # 0.0-1.0
    reasoning: str


# ============================================================
# Engine
# ============================================================

class ClosureRulesEngine:
    """Deterministic rule-based closure decider."""

    def __init__(self):
        settings = get_settings()
        cfg = settings.closure_rules

        self.empty_markers = {m.lower() for m in cfg.auto_no_markers}
        self.no_patterns = [re.compile(p, re.IGNORECASE) for p in cfg.auto_no_patterns]
        self.partial_patterns = [
            re.compile(p, re.IGNORECASE) for p in cfg.auto_partial_patterns
        ]

        self.min_chars_for_evaluation = cfg.min_chars_for_evaluation
        self.short_resolution_max_chars = cfg.short_resolution_max_chars

        log.info(
            f"✓ Closure rules engine ready: "
            f"{len(self.empty_markers)} markers, "
            f"{len(self.no_patterns)} no-patterns, "
            f"{len(self.partial_patterns)} partial-patterns"
        )

    # ----- Main entry point -----

    def evaluate(self, resolution_text: str, case_text: str = "") -> RuleDecision | None:
        """
        Try to decide closure via rules.

        Returns:
            RuleDecision if a rule fires
            None if no rule fires (caller should invoke LLM)
        """
        # ----- Rule 1: Null/empty -----
        if resolution_text is None:
            return RuleDecision(
                decision="No",
                rule_source=RuleSource.EMPTY,
                rule_confidence=1.0,
                reasoning="Resolution field is null/missing.",
            )

        text = str(resolution_text).strip()
        text_lower = text.lower()

        if not text:
            return RuleDecision(
                decision="No",
                rule_source=RuleSource.EMPTY,
                rule_confidence=1.0,
                reasoning="Resolution field is empty (whitespace only).",
            )

        # ----- Rule 2: Placeholder markers -----
        if text_lower in self.empty_markers:
            return RuleDecision(
                decision="No",
                rule_source=RuleSource.PLACEHOLDER,
                rule_confidence=1.0,
                reasoning=f"Resolution is a placeholder: '{text}'",
            )

        # ----- Rule 3: Administrative-only closure -----
        for pattern in self.no_patterns:
            if pattern.match(text_lower):
                return RuleDecision(
                    decision="No",
                    rule_source=RuleSource.ADMINISTRATIVE_ONLY,
                    rule_confidence=0.95,
                    reasoning=f"Administrative-only closure: '{text}' "
                              f"(no problem-solving content).",
                )

        # ----- Rule 4: Transfer/escalation → Partial -----
        # Check BEFORE "too short" since transfers can be brief
        for pattern in self.partial_patterns:
            if pattern.search(text_lower) or pattern.search(text):
                return RuleDecision(
                    decision="Partial",
                    rule_source=RuleSource.TRANSFER,
                    rule_confidence=0.92,
                    reasoning="Resolution indicates transfer/escalation "
                              "(not full closure).",
                )

        # ----- Rule 5: Too short -----
        if len(text) < self.min_chars_for_evaluation:
            return RuleDecision(
                decision="No",
                rule_source=RuleSource.TOO_SHORT,
                rule_confidence=0.85,
                reasoning=f"Resolution too short ({len(text)} chars < "
                          f"{self.min_chars_for_evaluation} minimum).",
            )

        # ----- No rule fired → LLM -----
        return None

    # ----- Helpers -----

    def is_borderline_short(self, resolution_text: str) -> bool:
        """
        Resolution is in the 'short but not auto-No' range.
        Used by ConfidenceScorer to discount LLM "Yes" verdicts when text is short.
        """
        if not resolution_text:
            return False
        length = len(str(resolution_text).strip())
        return self.min_chars_for_evaluation <= length < self.short_resolution_max_chars


@lru_cache(maxsize=1)
def get_closure_rules_engine() -> ClosureRulesEngine:
    """Singleton."""
    return ClosureRulesEngine()


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("Testing Closure Rules Engine...\n")
    engine = ClosureRulesEngine()

    test_cases = [
        ("", "No"),
        ("   ", "No"),
        ("-", "No"),
        ("N/A", "No"),
        ("None", "No"),
        ("Closed", "No"),
        ("Done", "No"),
        ("Resolved", "No"),
        ("OK", "No"),
        ("Transferred to Finance department", "Partial"),
        ("Escalated to manager for review", "Partial"),
        ("تم التحويل إلى قسم المالية", "Partial"),
        ("تمت الإحالة", "Partial"),
        ("Fixed", "No"),
        ("Reset password and verified login works", None),
        ("Customer informed about new policy and account updated", None),
        ("تم إصلاح المشكلة بعد إعادة تشغيل النظام والتحقق من سلامة البيانات", None),
    ]

    print(f"{'Input':<60} {'Expected':<10} {'Got':<10} {'Status'}")
    print("-" * 100)

    all_pass = True
    for text, expected in test_cases:
        result = engine.evaluate(text)
        got = result.decision if result else "LLM"
        expected_str = expected if expected else "LLM"
        status = "✓" if got == expected_str else "✗"
        if got != expected_str:
            all_pass = False
        display = text[:55] + "..." if len(text) > 55 else text
        print(f"{display:<60} {expected_str:<10} {got:<10} {status}")

    print()
    print("✅ All rule tests passed!" if all_pass else "❌ Some failed")

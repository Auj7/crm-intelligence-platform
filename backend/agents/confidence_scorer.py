"""
Multi-Source Confidence Scoring — THE HEART OF THE SYSTEM.

CRITICAL INSIGHT (per user feedback):
"الـ AI Confidence هذه نقطة حساسة جداً.
 أكبر خطأ ممكن تقع فيه: أن تجعل الموديل 'يخترع' confidence."

The Confidence is composed of 6 OBJECTIVE, MEASURABLE sources:

1. Embedding Similarity      → MemoryLookupResult.top_similarity
2. Taxonomy Match Strength   → AgentOutput.was_exact_match / fuzzy / fallback
3. Historical Consistency    → Agreement with few_shot examples
4. LLM Agreement             → Output vs top few_shot example
5. Output Validation         → Did agent fall back? JSON well-formed?
6. Rule Checks               → For closure: rule fired? For sub_cat: format ok?

Final score = weighted geometric mean (penalizes weak links).
Defensible because every component is traceable and measurable.
"""

from functools import lru_cache
from math import exp, log
from typing import Any

from pydantic import BaseModel, Field

from backend.agents.base import AgentOutput
from backend.agents.classifier import ClassifierResult
from backend.agents.closure_rules import RuleDecision
from backend.memory.semantic_memory import SemanticMatch
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# Data Models
# ============================================================

class ConfidenceComponents(BaseModel):
    """The 6 confidence sources for one column."""
    embedding_similarity: float = Field(0.5, ge=0.0, le=1.0)
    taxonomy_match_strength: float = Field(0.5, ge=0.0, le=1.0)
    historical_consistency: float = Field(0.5, ge=0.0, le=1.0)
    llm_agreement: float = Field(0.5, ge=0.0, le=1.0)
    output_validation: float = Field(0.5, ge=0.0, le=1.0)
    rule_checks: float = Field(0.5, ge=0.0, le=1.0)
    active_sources: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, float]:
        return {
            "emb_sim": round(self.embedding_similarity, 3),
            "tax_match": round(self.taxonomy_match_strength, 3),
            "hist_cons": round(self.historical_consistency, 3),
            "llm_agree": round(self.llm_agreement, 3),
            "validation": round(self.output_validation, 3),
            "rules": round(self.rule_checks, 3),
        }

    def composite_score(self, weights: dict[str, float]) -> float:
        """Weighted geometric mean of ACTIVE sources only."""
        items = [
            ("embedding_similarity", self.embedding_similarity),
            ("taxonomy_match_strength", self.taxonomy_match_strength),
            ("historical_consistency", self.historical_consistency),
            ("llm_agreement", self.llm_agreement),
            ("output_validation", self.output_validation),
            ("rule_checks", self.rule_checks),
        ]
        log_sum = 0.0
        weight_sum = 0.0
        for name, score in items:
            if name not in self.active_sources:
                continue
            w = weights.get(name, 1.0)
            safe_score = max(0.001, min(1.0, score))
            log_sum += w * log(safe_score)
            weight_sum += w

        return exp(log_sum / weight_sum) if weight_sum > 0 else 0.5


class ColumnConfidence(BaseModel):
    """Per-column confidence result."""
    column_name: str
    score: float
    tier: str
    components: ConfidenceComponents
    needs_review: bool = False


class OverallConfidence(BaseModel):
    """Aggregated confidence across all 5 columns."""
    overall_score: float
    overall_tier: str
    per_column: dict[str, ColumnConfidence] = Field(default_factory=dict)
    needs_review: bool = False
    summary: str = ""

    def to_breakdown_dict(self) -> dict[str, Any]:
        return {
            "overall": round(self.overall_score, 3),
            "tier": self.overall_tier,
            "needs_review": self.needs_review,
            "columns": {
                name: {
                    "score": round(cc.score, 3),
                    "tier": cc.tier,
                    "components": cc.components.to_dict(),
                }
                for name, cc in self.per_column.items()
            },
        }


# ============================================================
# Scorer
# ============================================================

class ConfidenceScorer:
    """Sole authority on confidence — no agent reports its own."""

    # Per-column weights for the 6 components
    COMPONENT_WEIGHTS = {
        "sector": {
            "embedding_similarity": 0.25,
            "historical_consistency": 0.20,
            "taxonomy_match_strength": 0.30,
            "llm_agreement": 0.10,
            "output_validation": 0.10,
            "rule_checks": 0.05,
        },
        "category": {
            "embedding_similarity": 0.20,
            "historical_consistency": 0.20,
            "taxonomy_match_strength": 0.30,
            "llm_agreement": 0.15,
            "output_validation": 0.10,
            "rule_checks": 0.05,
        },
        "sub_category": {
            "embedding_similarity": 0.25,
            "historical_consistency": 0.15,
            "taxonomy_match_strength": 0.20,
            "llm_agreement": 0.15,
            "output_validation": 0.15,
            "rule_checks": 0.10,
        },
        "root_cause": {
            "embedding_similarity": 0.20,
            "historical_consistency": 0.15,
            "taxonomy_match_strength": 0.20,
            "llm_agreement": 0.10,
            "output_validation": 0.20,
            "rule_checks": 0.15,
        },
        "closure": {
            # Rules are the STRONGEST signal for closure
            "embedding_similarity": 0.10,
            "historical_consistency": 0.10,
            "taxonomy_match_strength": 0.10,
            "llm_agreement": 0.10,
            "output_validation": 0.15,
            "rule_checks": 0.45,
        },
    }

    # Inter-column weights for OVERALL
    COLUMN_WEIGHTS = {
        "sector": 1.5,
        "category": 1.3,
        "sub_category": 1.0,
        "root_cause": 0.9,
        "closure": 1.0,
    }

    def __init__(self):
        from backend.core.config import get_settings
        s = get_settings()
        self.high_threshold = s.classification.confidence.high_threshold
        self.medium_threshold = s.classification.confidence.medium_threshold
        self.review_threshold = s.classification.confidence.review_threshold

    # ============================================================
    # PER-COLUMN SCORERS
    # ============================================================

    def score_sector(
        self,
        cls_result: ClassifierResult,
        few_shot: list[SemanticMatch],
        top_similarity: float,
    ) -> ColumnConfidence:
        c = ConfidenceComponents()
        active = []

        # 1. Embedding sim
        if top_similarity > 0:
            c.embedding_similarity = top_similarity
            active.append("embedding_similarity")

        # 2. Taxonomy match
        if cls_result.sector_was_exact_match:
            c.taxonomy_match_strength = 1.0
        elif cls_result.sector_was_fuzzy_match:
            c.taxonomy_match_strength = 0.55
        elif cls_result.sector_was_fallback:
            c.taxonomy_match_strength = 0.15
        else:
            c.taxonomy_match_strength = 0.40
        active.append("taxonomy_match_strength")

        # 3. Historical consistency
        c.historical_consistency = self._consistency_score(
            cls_result.sector, few_shot, "sector"
        )
        if few_shot:
            active.append("historical_consistency")

        # 4. LLM agreement
        if few_shot:
            c.llm_agreement = 1.0 if few_shot[0].sector == cls_result.sector else 0.35
            active.append("llm_agreement")

        # 5. Validation
        c.output_validation = 0.0 if cls_result.sector_was_fallback else 1.0
        active.append("output_validation")

        # 6. Rules — neutral (taxonomy IS the rule for sector)
        c.rule_checks = 0.7
        active.append("rule_checks")

        c.active_sources = active
        return self._build_column_confidence("sector", c)

    def score_category(
        self,
        cls_result: ClassifierResult,
        few_shot: list[SemanticMatch],
        top_similarity: float,
    ) -> ColumnConfidence:
        c = ConfidenceComponents()
        active = []

        if top_similarity > 0:
            c.embedding_similarity = top_similarity
            active.append("embedding_similarity")

        if cls_result.category_was_exact_match:
            c.taxonomy_match_strength = 1.0
        elif cls_result.category_was_fuzzy_match:
            c.taxonomy_match_strength = 0.55
        elif cls_result.category_was_fallback:
            c.taxonomy_match_strength = 0.15
        else:
            c.taxonomy_match_strength = 0.40
        active.append("taxonomy_match_strength")

        c.historical_consistency = self._consistency_score(
            cls_result.category, few_shot, "category"
        )
        if few_shot:
            active.append("historical_consistency")

        # Cross-check: top example must agree on BOTH sector + category
        if few_shot:
            top_ex = few_shot[0]
            cat_match = top_ex.category == cls_result.category
            sec_match = top_ex.sector == cls_result.sector
            if cat_match and sec_match:
                c.llm_agreement = 1.0
            elif cat_match:
                c.llm_agreement = 0.6
            else:
                c.llm_agreement = 0.3
            active.append("llm_agreement")

        c.output_validation = 0.0 if cls_result.category_was_fallback else 1.0
        active.append("output_validation")

        c.rule_checks = 0.7
        active.append("rule_checks")

        c.active_sources = active
        return self._build_column_confidence("category", c)

    def score_sub_category(
        self,
        agent_output: AgentOutput,
        dictionary_size: int,
        few_shot: list[SemanticMatch],
        top_similarity: float,
    ) -> ColumnConfidence:
        c = ConfidenceComponents()
        active = []

        if top_similarity > 0:
            c.embedding_similarity = top_similarity
            active.append("embedding_similarity")

        # Taxonomy match (for auto-built dictionary)
        if agent_output.was_exact_match:
            c.taxonomy_match_strength = 1.0
        elif agent_output.was_reused and agent_output.was_fuzzy_match:
            c.taxonomy_match_strength = agent_output.match_similarity
        elif agent_output.was_fallback:
            c.taxonomy_match_strength = 0.15
        else:
            # Newly added — depends on dictionary maturity
            if dictionary_size < 10:
                c.taxonomy_match_strength = 0.65
            elif dictionary_size < 50:
                c.taxonomy_match_strength = 0.45
            else:
                c.taxonomy_match_strength = 0.30
        active.append("taxonomy_match_strength")

        c.historical_consistency = self._consistency_score(
            agent_output.value, few_shot, "sub_category"
        )
        if few_shot:
            active.append("historical_consistency")

        if few_shot:
            c.llm_agreement = 1.0 if few_shot[0].sub_category == agent_output.value else 0.4
            active.append("llm_agreement")

        c.output_validation = 0.0 if agent_output.was_fallback else 1.0
        active.append("output_validation")

        c.rule_checks = self._format_rule_score(agent_output.value)
        active.append("rule_checks")

        c.active_sources = active
        return self._build_column_confidence("sub_category", c)

    def score_root_cause(
        self,
        agent_output: AgentOutput,
        dictionary_size: int,
        few_shot: list[SemanticMatch],
        top_similarity: float,
        has_resolution_context: bool,
    ) -> ColumnConfidence:
        c = ConfidenceComponents()
        active = []

        if top_similarity > 0:
            c.embedding_similarity = top_similarity
            active.append("embedding_similarity")

        if agent_output.was_exact_match:
            c.taxonomy_match_strength = 1.0
        elif agent_output.was_reused and agent_output.was_fuzzy_match:
            c.taxonomy_match_strength = agent_output.match_similarity
        elif agent_output.was_fallback:
            c.taxonomy_match_strength = 0.10
        else:
            if dictionary_size < 10:
                c.taxonomy_match_strength = 0.60
            elif dictionary_size < 50:
                c.taxonomy_match_strength = 0.40
            else:
                c.taxonomy_match_strength = 0.25
        active.append("taxonomy_match_strength")

        c.historical_consistency = self._consistency_score(
            agent_output.value, few_shot, "root_cause"
        )
        if few_shot:
            active.append("historical_consistency")

        if few_shot:
            c.llm_agreement = 1.0 if few_shot[0].root_cause == agent_output.value else 0.4
            active.append("llm_agreement")

        c.output_validation = 0.0 if agent_output.was_fallback else 1.0
        active.append("output_validation")

        # Penalize when we have no resolution context (just guessing from symptoms)
        rule_score = self._format_rule_score(agent_output.value)
        if not has_resolution_context:
            rule_score *= 0.7
        c.rule_checks = rule_score
        active.append("rule_checks")

        c.active_sources = active
        return self._build_column_confidence("root_cause", c)

    def score_closure(
        self,
        decision: str,
        rule_decision: RuleDecision | None,
        llm_output: AgentOutput | None,
        resolution_text: str,
        few_shot: list[SemanticMatch],
        top_similarity: float,
        is_borderline_short: bool,
    ) -> ColumnConfidence:
        c = ConfidenceComponents()
        active = []

        if top_similarity > 0:
            c.embedding_similarity = top_similarity
            active.append("embedding_similarity")

        # 3 valid closure values
        c.taxonomy_match_strength = 1.0 if decision in {"Yes", "No", "Partial"} else 0.0
        active.append("taxonomy_match_strength")

        c.historical_consistency = self._consistency_score(decision, few_shot, "closure")
        if few_shot:
            active.append("historical_consistency")

        # LLM agreement (with few-shot if available)
        if few_shot:
            if llm_output:
                c.llm_agreement = 1.0 if few_shot[0].closure == decision else 0.4
            elif rule_decision:
                # Rule fired; still check vs history
                c.llm_agreement = 0.85 if few_shot[0].closure == decision else 0.5
            active.append("llm_agreement")

        # Validation
        if rule_decision is not None:
            c.output_validation = 1.0  # Deterministic
        elif llm_output and not llm_output.was_fallback:
            c.output_validation = 1.0
        else:
            c.output_validation = 0.0
        active.append("output_validation")

        # Rules — THIS IS THE KEY for closure
        if rule_decision is not None:
            c.rule_checks = rule_decision.rule_confidence
        elif llm_output is not None:
            if is_borderline_short and decision == "Yes":
                c.rule_checks = 0.55  # Lean toward review
            else:
                c.rule_checks = 0.80
        else:
            c.rule_checks = 0.30
        active.append("rule_checks")

        c.active_sources = active
        return self._build_column_confidence("closure", c)

    # ============================================================
    # AGGREGATION
    # ============================================================

    def aggregate(
        self,
        sector_conf: ColumnConfidence,
        category_conf: ColumnConfidence,
        sub_category_conf: ColumnConfidence,
        root_cause_conf: ColumnConfidence,
        closure_conf: ColumnConfidence,
    ) -> OverallConfidence:
        per_column = {
            "sector": sector_conf,
            "category": category_conf,
            "sub_category": sub_category_conf,
            "root_cause": root_cause_conf,
            "closure": closure_conf,
        }

        # Weighted geometric mean across columns
        log_sum = 0.0
        weight_sum = 0.0
        for col_name, cc in per_column.items():
            w = self.COLUMN_WEIGHTS[col_name]
            safe = max(0.001, min(1.0, cc.score))
            log_sum += w * log(safe)
            weight_sum += w

        overall = round(exp(log_sum / weight_sum), 3)

        tier = ("High" if overall >= self.high_threshold
                else "Medium" if overall >= self.medium_threshold
                else "Low")

        needs_review = any(cc.score < self.review_threshold for cc in per_column.values())
        summary = self._format_summary(overall, tier, per_column, needs_review)

        return OverallConfidence(
            overall_score=overall,
            overall_tier=tier,
            per_column=per_column,
            needs_review=needs_review,
            summary=summary,
        )

    # ============================================================
    # INTERNAL HELPERS
    # ============================================================

    def _build_column_confidence(
        self, column_name: str, components: ConfidenceComponents
    ) -> ColumnConfidence:
        weights = self.COMPONENT_WEIGHTS[column_name]
        score = round(components.composite_score(weights), 3)
        tier = ("High" if score >= self.high_threshold
                else "Medium" if score >= self.medium_threshold
                else "Low")
        return ColumnConfidence(
            column_name=column_name,
            score=score,
            tier=tier,
            components=components,
            needs_review=(score < self.review_threshold),
        )

    @staticmethod
    def _consistency_score(target: str, examples: list[SemanticMatch], field: str) -> float:
        """How consistent is target with the same field in past examples."""
        if not examples:
            return 0.5
        values = [getattr(ex, field, "") for ex in examples]
        if not values:
            return 0.5
        matches = sum(1 for v in values if v == target)
        ratio = matches / len(values)
        if ratio == 1.0:
            return 1.0
        elif ratio >= 0.7:
            return 0.85
        elif ratio >= 0.5:
            return 0.65
        elif ratio >= 0.3:
            return 0.45
        else:
            return 0.25

    @staticmethod
    def _format_rule_score(value: str) -> float:
        """Sanity rules for sub-cat / root-cause values (length, fallback)."""
        if not value or value in ("Other", "Unknown"):
            return 0.2
        n = len(value.split())
        if 2 <= n <= 4:
            return 0.95
        elif n == 1:
            return 0.70
        elif 5 <= n <= 6:
            return 0.75
        else:
            return 0.60

    def _format_summary(
        self,
        overall: float,
        tier: str,
        per_column: dict[str, ColumnConfidence],
        needs_review: bool,
    ) -> str:
        """
        Format the AI Confidence column string:
        Example: "87% [High] · Sec:95 Cat:88 SubC:82 Cause:78 Close:92"
        """
        pct = int(round(overall * 100))
        flag = " ⚠" if needs_review else ""
        breakdown = (
            f"Sec:{int(per_column['sector'].score * 100)} "
            f"Cat:{int(per_column['category'].score * 100)} "
            f"SubC:{int(per_column['sub_category'].score * 100)} "
            f"Cause:{int(per_column['root_cause'].score * 100)} "
            f"Close:{int(per_column['closure'].score * 100)}"
        )
        return f"{pct}% [{tier}]{flag} · {breakdown}"


@lru_cache(maxsize=1)
def get_confidence_scorer() -> ConfidenceScorer:
    return ConfidenceScorer()


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("Testing Confidence Scorer...\n")
    scorer = ConfidenceScorer()

    # Scenario 1: Perfect classification (everything exact, has history)
    cls = ClassifierResult(
        sector="Digital Government & e-Services",
        category="Authentication & Access",
        sector_was_exact_match=True,
        category_was_exact_match=True,
    )
    sub_out = AgentOutput(value="Login Failure", was_exact_match=True, was_reused=True, match_similarity=1.0)
    rc_out = AgentOutput(value="System Error", was_exact_match=True, was_reused=True, match_similarity=1.0)
    closure_llm = AgentOutput(value="Yes", was_exact_match=True)

    sec = scorer.score_sector(cls, [], 0.0)
    cat = scorer.score_category(cls, [], 0.0)
    sub = scorer.score_sub_category(sub_out, 30, [], 0.0)
    rc = scorer.score_root_cause(rc_out, 20, [], 0.0, has_resolution_context=True)
    cl = scorer.score_closure(
        decision="Yes", rule_decision=None, llm_output=closure_llm,
        resolution_text="Password reset and verified working",
        few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )

    overall = scorer.aggregate(sec, cat, sub, rc, cl)
    print(f"Scenario 1 (perfect): {overall.summary}")
    assert overall.overall_tier == "High", f"Expected High, got {overall.overall_tier}"

    # Scenario 2: Fallback everywhere (sector=Other)
    cls_bad = ClassifierResult(
        sector="Other", category="Other",
        sector_was_fallback=True, category_was_fallback=True,
    )
    sub_bad = AgentOutput(value="Other", was_fallback=True)
    rc_bad = AgentOutput(value="Unknown", was_fallback=True)
    cl_bad_llm = AgentOutput(value="No", was_exact_match=True)

    sec_b = scorer.score_sector(cls_bad, [], 0.0)
    cat_b = scorer.score_category(cls_bad, [], 0.0)
    sub_b = scorer.score_sub_category(sub_bad, 50, [], 0.0)
    rc_b = scorer.score_root_cause(rc_bad, 30, [], 0.0, has_resolution_context=False)
    cl_b = scorer.score_closure(
        decision="No", rule_decision=None, llm_output=cl_bad_llm,
        resolution_text="", few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )
    overall_b = scorer.aggregate(sec_b, cat_b, sub_b, rc_b, cl_b)
    print(f"Scenario 2 (fallbacks): {overall_b.summary}")
    assert overall_b.overall_tier == "Low", f"Expected Low, got {overall_b.overall_tier}"
    assert overall_b.needs_review

    # Scenario 3: Closure via rule (empty resolution)
    from backend.agents.closure_rules import RuleDecision, RuleSource
    rule_dec = RuleDecision(
        decision="No", rule_source=RuleSource.EMPTY,
        rule_confidence=1.0, reasoning="Empty resolution",
    )
    cl_rule = scorer.score_closure(
        decision="No", rule_decision=rule_dec, llm_output=None,
        resolution_text="", few_shot=[], top_similarity=0.0, is_borderline_short=False,
    )
    print(f"\nClosure via rule (empty): score={cl_rule.score} tier={cl_rule.tier}")
    assert cl_rule.score >= 0.85, f"Rule-based closure should be high confidence, got {cl_rule.score}"

    print("\n✅ Confidence Scorer OK — All scenarios validated")

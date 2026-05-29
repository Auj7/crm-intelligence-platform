"""
Classification Pipeline — Orchestrates all agents + memory + confidence scorer.

For each CRM case:
1. Memory lookup (Tier 1/2/3 routing)
2. If memory exact hit → use it, skip LLM (compute confidence from cache)
3. Otherwise:
   a. Classifier (Sector + Category) — must run first
   b. SubCategory + RootCause + Closure run IN PARALLEL
   c. ConfidenceScorer computes the 6-source confidence
4. Write result back to memory for future lookups

The agents that don't depend on each other run in parallel via asyncio.gather().
"""

import asyncio
import time

from pydantic import BaseModel, Field

from backend.agents.base import AgentInput, AgentOutput
from backend.agents.classifier import ClassifierAgent
from backend.agents.closure_coordinator import ClosureCoordinator, ClosureResult
from backend.agents.closure_judge import ClosureJudgeAgent
from backend.agents.confidence_scorer import (
    ConfidenceScorer,
    OverallConfidence,
    get_confidence_scorer,
)
from backend.agents.root_cause import RootCauseAgent
from backend.agents.sub_category import SubCategoryAgent
from backend.data.taxonomy_loader import Taxonomy
from backend.llm.client import get_primary_client, get_reasoning_client
from backend.memory.coordinator import (
    FullClassification,
    MemoryCoordinator,
    MemoryTier,
)
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Result type for a fully-processed case
# ============================================================

class ProcessedCase(BaseModel):
    """Complete result for one CRM case — all 6 output columns."""

    # The 6 output columns
    sector: str
    category: str
    sub_category: str
    root_cause: str
    confidence: str       # The "AI Confidence" formatted string
    closure: str          # "Yes" | "No" | "Partial"

    # Audit-trail metadata
    processing_tier: str          # cache | semantic_exact | semantic_few_shot | llm_required
    closure_decided_by: str = ""  # rules | llm | fallback | cache
    confidence_score: float = 0.0
    confidence_tier: str = ""     # High | Medium | Low
    needs_review: bool = False
    confidence_breakdown: dict = Field(default_factory=dict)
    processing_time_ms: float = 0.0
    reasoning: str = ""


# ============================================================
# Pipeline
# ============================================================

class ClassificationPipeline:
    """
    End-to-end pipeline that classifies one CRM case through all 6 columns.

    Initialize once, reuse across many cases (async-safe).
    """

    def __init__(self):
        log.info("Initializing classification pipeline...")

        # Load taxonomy (shared, immutable)
        self.taxonomy = Taxonomy.load()

        # Initialize memory coordinator
        self.memory = MemoryCoordinator()

        # Initialize LLM clients
        primary = get_primary_client()
        reasoning = get_reasoning_client()

        # Initialize agents
        self.classifier = ClassifierAgent(client=primary, taxonomy=self.taxonomy)
        self.sub_cat = SubCategoryAgent(client=primary, memory_coordinator=self.memory)
        self.root_cause = RootCauseAgent(client=reasoning, memory_coordinator=self.memory)

        # Closure: LLM judge + rules-first coordinator
        closure_llm = ClosureJudgeAgent(client=primary)
        self.closure = ClosureCoordinator(llm_judge=closure_llm)

        # Confidence scorer (no LLM)
        self.scorer: ConfidenceScorer = get_confidence_scorer()

        log.info("✓ Pipeline ready (4 agents + closure coordinator + confidence scorer)")

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------

    async def process_case(
        self,
        info_field: str,
        resolution_field: str = "",
    ) -> ProcessedCase:
        """
        Process a single CRM case.

        Args:
            info_field: Combined case info (Entity, Case Type, Title, Description...)
            resolution_field: Resolution text for closure

        Returns:
            ProcessedCase with all 6 output columns + audit metadata
        """
        start = time.perf_counter()

        # ============================================================
        # Step 1: Memory Lookup
        # ============================================================
        memory_result = self.memory.lookup(info_field)

        # If memory has an exact-enough match, use it (still re-judge closure
        # because the resolution may have changed)
        if memory_result.is_from_cache:
            return await self._handle_cache_hit(
                info_field, resolution_field, memory_result, start
            )

        # ============================================================
        # Step 2: Build few-shot context (if any)
        # ============================================================
        few_shot_dicts = []
        few_shot_matches = []
        if memory_result.has_few_shot_examples:
            few_shot_matches = memory_result.few_shot_examples
            few_shot_dicts = [
                {
                    "text": ex.text,
                    "sector": ex.sector,
                    "category": ex.category,
                    "sub_category": ex.sub_category,
                    "root_cause": ex.root_cause,
                }
                for ex in few_shot_matches
            ]

        # ============================================================
        # Step 3: Classifier (Sector + Category) — must run first
        # ============================================================
        cls_input = AgentInput(
            case_text=info_field,
            resolution_text=resolution_field,
            few_shot_examples=few_shot_dicts,
        )
        cls_output: AgentOutput = await self.classifier.classify(cls_input)
        cls_result = ClassifierAgent.extract_result(cls_output)

        # ============================================================
        # Step 4: Run Sub-Cat, Root Cause, Closure in PARALLEL
        # ============================================================
        downstream_input = AgentInput(
            case_text=info_field,
            resolution_text=resolution_field,
            sector=cls_result.sector,
            category=cls_result.category,
            few_shot_examples=few_shot_dicts,
        )

        sub_task = self.sub_cat.classify(downstream_input)
        rc_task = self.root_cause.classify(downstream_input)
        closure_task = self.closure.decide(info_field, resolution_field)

        sub_output, rc_output, closure_result = await asyncio.gather(
            sub_task, rc_task, closure_task,
        )

        # ============================================================
        # Step 5: Compute Confidence (6-source per column)
        # ============================================================
        sub_cat_dict_size = self.memory.sub_category_size()
        rc_dict_size = self.memory.root_cause_size()
        has_resolution = bool(resolution_field and resolution_field.strip())

        sec_conf = self.scorer.score_sector(
            cls_result, few_shot_matches, memory_result.top_similarity
        )
        cat_conf = self.scorer.score_category(
            cls_result, few_shot_matches, memory_result.top_similarity
        )
        sub_conf = self.scorer.score_sub_category(
            sub_output, sub_cat_dict_size, few_shot_matches, memory_result.top_similarity
        )
        rc_conf = self.scorer.score_root_cause(
            rc_output, rc_dict_size, few_shot_matches,
            memory_result.top_similarity, has_resolution_context=has_resolution,
        )
        cl_conf = self.scorer.score_closure(
            decision=closure_result.decision,
            rule_decision=closure_result.rule_decision,
            llm_output=closure_result.llm_output,
            resolution_text=resolution_field,
            few_shot=few_shot_matches,
            top_similarity=memory_result.top_similarity,
            is_borderline_short=closure_result.is_borderline_short,
        )

        overall: OverallConfidence = self.scorer.aggregate(
            sec_conf, cat_conf, sub_conf, rc_conf, cl_conf
        )

        # ============================================================
        # Step 6: Build Final Result + Remember
        # ============================================================
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Build reasoning summary
        reasoning_parts = []
        if cls_output.reasoning:
            reasoning_parts.append(f"Classification: {cls_output.reasoning}")
        if rc_output.reasoning:
            reasoning_parts.append(f"Cause: {rc_output.reasoning}")
        if closure_result.rule_decision:
            reasoning_parts.append(f"Closure (rule): {closure_result.rule_decision.reasoning}")
        elif closure_result.llm_output:
            reasoning_parts.append(f"Closure (LLM): {closure_result.llm_output.reasoning}")
        reasoning = " | ".join(reasoning_parts)

        result = ProcessedCase(
            sector=cls_result.sector,
            category=cls_result.category,
            sub_category=sub_output.value,
            root_cause=rc_output.value,
            confidence=overall.summary,
            closure=closure_result.decision,
            processing_tier=memory_result.tier.value,
            closure_decided_by=closure_result.decided_by,
            confidence_score=overall.overall_score,
            confidence_tier=overall.overall_tier,
            needs_review=overall.needs_review,
            confidence_breakdown=overall.to_breakdown_dict(),
            processing_time_ms=elapsed_ms,
            reasoning=reasoning,
        )

        # Remember in memory (only if confidence is reasonable)
        if overall.overall_score >= 0.5:
            self.memory.remember(
                info_field,
                FullClassification(
                    sector=result.sector,
                    category=result.category,
                    sub_category=result.sub_category,
                    root_cause=result.root_cause,
                    closure=result.closure,
                    overall_confidence=overall.overall_score,
                    confidence_breakdown=overall.to_breakdown_dict(),
                    confidence_summary=overall.summary,
                ),
            )

        return result

    # ----------------------------------------------------------
    # Cache-hit fast path
    # ----------------------------------------------------------

    async def _handle_cache_hit(
        self,
        info_field: str,
        resolution_field: str,
        memory_result,
        start_time: float,
    ) -> ProcessedCase:
        """
        Fast path when memory returns an exact-enough match.
        We still re-judge closure because the resolution may differ.
        """
        cached = memory_result.classification

        # Re-judge closure if resolution is provided (it may differ from cached)
        if resolution_field and resolution_field.strip():
            closure_result = await self.closure.decide(info_field, resolution_field)
            closure_decision = closure_result.decision

            # Quick closure-only confidence (no need to re-score everything)
            cl_conf = self.scorer.score_closure(
                decision=closure_result.decision,
                rule_decision=closure_result.rule_decision,
                llm_output=closure_result.llm_output,
                resolution_text=resolution_field,
                few_shot=[],
                top_similarity=memory_result.top_similarity,
                is_borderline_short=closure_result.is_borderline_short,
            )

            # Compose final confidence: use cached cls scores + new closure
            # We approximate other columns from cached_overall (they didn't re-run)
            cached_score = cached.overall_confidence

            # Build a simplified breakdown
            simplified = {
                "overall": round((cached_score + cl_conf.score) / 2, 3),
                "tier": "High" if cached_score >= 0.85 else "Medium" if cached_score >= 0.65 else "Low",
                "closure_decided_by": closure_result.decided_by,
                "from_cache": True,
            }
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            return ProcessedCase(
                sector=cached.sector,
                category=cached.category,
                sub_category=cached.sub_category,
                root_cause=cached.root_cause,
                confidence=cached.confidence_summary or f"{int(cached_score*100)}% [cached]",
                closure=closure_decision,
                processing_tier=memory_result.tier.value,
                closure_decided_by=closure_result.decided_by,
                confidence_score=cached_score,
                confidence_tier=simplified["tier"],
                needs_review=cached_score < self.scorer.review_threshold,
                confidence_breakdown=simplified,
                processing_time_ms=elapsed_ms,
                reasoning="Retrieved from memory; closure re-judged",
            )

        # No resolution → use closure from cache
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return ProcessedCase(
            sector=cached.sector,
            category=cached.category,
            sub_category=cached.sub_category,
            root_cause=cached.root_cause,
            confidence=cached.confidence_summary or f"{int(cached.overall_confidence*100)}% [cached]",
            closure=cached.closure,
            processing_tier=memory_result.tier.value,
            closure_decided_by="cache",
            confidence_score=cached.overall_confidence,
            confidence_tier="High" if cached.overall_confidence >= 0.85
                            else "Medium" if cached.overall_confidence >= 0.65 else "Low",
            needs_review=cached.overall_confidence < self.scorer.review_threshold,
            confidence_breakdown={"from_cache": True, "overall": cached.overall_confidence},
            processing_time_ms=elapsed_ms,
            reasoning="Full cache hit (no resolution change)",
        )


# ============================================================
# Singleton accessor
# ============================================================

_pipeline_instance: ClassificationPipeline | None = None


def get_pipeline() -> ClassificationPipeline:
    """Get or create the singleton pipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = ClassificationPipeline()
    return _pipeline_instance

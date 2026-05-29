"""
Closure Coordinator — Combines rules engine + LLM judge.

Flow:
1. Try ClosureRulesEngine first (deterministic, instant)
2. If rules decided → return rule decision (skip LLM)
3. If rules said "no decision" → invoke ClosureJudgeAgent (LLM)

This is what the user explicitly asked for:
"Rule-based layer فوق الـ LLM. لا تجعل الـ LLM يحكم كل شيء وحده."
"""

from pydantic import BaseModel

from backend.agents.base import AgentInput, AgentOutput
from backend.agents.closure_judge import ClosureJudgeAgent
from backend.agents.closure_rules import (
    ClosureRulesEngine,
    RuleDecision,
    RuleSource,
    get_closure_rules_engine,
)
from backend.utils.logger import get_logger

log = get_logger(__name__)


class ClosureResult(BaseModel):
    """Unified output from the closure coordinator."""
    decision: str                              # "Yes" | "No" | "Partial"
    rule_decision: RuleDecision | None = None  # Set if rules fired
    llm_output: AgentOutput | None = None      # Set if LLM was called
    is_borderline_short: bool = False          # Signal for confidence scorer
    decided_by: str = ""                       # "rules" | "llm" | "fallback"

    @property
    def used_rules(self) -> bool:
        return self.rule_decision is not None

    @property
    def used_llm(self) -> bool:
        return self.llm_output is not None


class ClosureCoordinator:
    """
    Decides closure using rules first, then LLM as fallback.

    Initialize once, reuse across many cases.
    """

    def __init__(self, llm_judge: ClosureJudgeAgent):
        self.rules = get_closure_rules_engine()
        self.llm_judge = llm_judge
        log.info("✓ Closure coordinator ready (Rules → LLM fallback)")

    async def decide(self, case_text: str, resolution_text: str) -> ClosureResult:
        """
        Determine closure decision.

        Args:
            case_text: The case info
            resolution_text: The Resolution field

        Returns:
            ClosureResult with decision + which layer decided
        """
        # ----- Step 1: Try rules -----
        rule_decision = self.rules.evaluate(resolution_text, case_text)
        is_borderline = self.rules.is_borderline_short(resolution_text)

        if rule_decision is not None:
            log.debug(f"Closure decided by RULE: {rule_decision.rule_source.value} "
                      f"→ {rule_decision.decision}")
            return ClosureResult(
                decision=rule_decision.decision,
                rule_decision=rule_decision,
                is_borderline_short=is_borderline,
                decided_by="rules",
            )

        # ----- Step 2: Rules can't decide → use LLM -----
        log.debug("Closure: rules deferred, calling LLM judge")
        llm_input = AgentInput(case_text=case_text, resolution_text=resolution_text)
        try:
            llm_out = await self.llm_judge.classify(llm_input)
            return ClosureResult(
                decision=llm_out.value,
                llm_output=llm_out,
                is_borderline_short=is_borderline,
                decided_by="llm",
            )
        except Exception as e:
            log.error(f"LLM closure judge failed: {e}")
            # Fallback to "No" with low confidence signal
            return ClosureResult(
                decision="No",
                rule_decision=RuleDecision(
                    decision="No",
                    rule_source=RuleSource.NO_RULE_FIRED,
                    rule_confidence=0.3,
                    reasoning=f"Both rules and LLM failed: {e}",
                ),
                is_borderline_short=is_borderline,
                decided_by="fallback",
            )

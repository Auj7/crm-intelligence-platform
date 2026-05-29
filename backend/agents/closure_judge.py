"""
Closure Judge Agent — Evaluates if resolution adequately closes the case.

IMPORTANT: This agent is the LAST RESORT.
The Phase 4 ClosureRulesEngine handles the obvious cases first:
  - Empty/whitespace resolution → No (instant, no LLM)
  - "transferred to" / "تم التحويل" → Partial (instant)
  - Very short text (< threshold) → likely No

Only AMBIGUOUS cases reach this agent. This saves time and improves accuracy
(rules are deterministic; LLM is for genuine judgment calls).

Output:
- "Yes": Resolution clearly addresses the issue
- "Partial": Addresses part, redirects, or interim step
- "No": Vague/irrelevant resolution
"""

from backend.agents.base import AgentInput, AgentOutput, BaseAgent
from backend.utils.logger import get_logger

log = get_logger(__name__)


VALID_CLOSURE_VALUES = {"Yes", "No", "Partial"}


class ClosureJudgeAgent(BaseAgent):
    """LLM-based closure judge — invoked only when rules can't decide."""

    persona_key = "closure_judge"
    prompt_key = "judge_closure"

    def build_prompt(self, input_data: AgentInput) -> str:
        return self.format_template(
            case_info=input_data.case_text,
            resolution_text=input_data.resolution_text or "(empty)",
        )

    def process_output(self, response: dict, input_data: AgentInput) -> AgentOutput:
        proposed = str(response.get("closure", "No")).strip().title()
        was_exact_match = False
        was_fallback = False

        if proposed in VALID_CLOSURE_VALUES:
            was_exact_match = True
        else:
            # Normalize common variations
            lower = proposed.lower()
            if lower in ("y", "yes", "true", "closed", "resolved", "solved"):
                proposed = "Yes"
                was_exact_match = True
            elif lower in ("n", "no", "false", "open", "unresolved"):
                proposed = "No"
                was_exact_match = True
            elif lower in ("p", "partial", "partially", "redirected", "transferred"):
                proposed = "Partial"
                was_exact_match = True
            else:
                log.warning(f"Invalid closure value '{proposed}' → 'No'")
                proposed = "No"
                was_fallback = True

        # Extract auxiliary signals (used by Phase 4 confidence scorer)
        addresses_issue = bool(response.get("addresses_issue", False))
        is_transfer = bool(response.get("is_transfer", False))

        return AgentOutput(
            value=proposed,
            was_exact_match=was_exact_match,
            was_fallback=was_fallback,
            reasoning=response.get("reasoning", ""),
            raw_response={
                **response,
                "_signals": {
                    "addresses_issue": addresses_issue,
                    "is_transfer": is_transfer,
                },
            },
        )

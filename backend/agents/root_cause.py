"""
Root Cause Agent — Identifies the FUNDAMENTAL cause behind a case.

Uses a deeper reasoning model (DeepSeek-R1-Distill) because distinguishing
symptoms from causes is non-trivial.

Examples:
- Symptom: "User can't login"  →  Cause: "Expired Credentials"
- Symptom: "Payment failed"    →  Cause: "Network Timeout"
- Symptom: "Wrong document"    →  Cause: "User Input Error"

Like Sub-Category, this builds vocabulary bottom-up via AutoDictionary.
"""

from backend.agents.base import AgentInput, AgentOutput, BaseAgent
from backend.memory.coordinator import MemoryCoordinator
from backend.utils.logger import get_logger

log = get_logger(__name__)


class RootCauseAgent(BaseAgent):
    """Identifies root causes using deep reasoning + auto-dictionary."""

    persona_key = "reasoner"
    prompt_key = "analyze_root_cause"

    def __init__(self, client, memory_coordinator: MemoryCoordinator):
        super().__init__(client)
        self.memory = memory_coordinator

    def build_prompt(self, input_data: AgentInput) -> str:
        existing = self.memory.get_root_causes_for_prompt(max_items=50)
        return self.format_template(
            sector=input_data.sector or "Unknown",
            category=input_data.category or "Unknown",
            sub_category=input_data.sub_category or "Unknown",
            case_info=input_data.case_text,
            resolution_text=input_data.resolution_text or "(no resolution provided)",
            existing_root_causes=existing,
        )

    def process_output(self, response: dict, input_data: AgentInput) -> AgentOutput:
        proposed = (response.get("root_cause") or "Unknown").strip()

        resolved = self.memory.resolve_root_cause(proposed)

        was_exact = resolved.exact_match
        was_fuzzy = (not resolved.is_new and not resolved.exact_match)
        was_reused = not resolved.is_new
        was_fallback = (resolved.canonical_value in ("Other", "Unknown"))

        return AgentOutput(
            value=resolved.canonical_value,
            was_exact_match=was_exact,
            was_fuzzy_match=was_fuzzy,
            was_fallback=was_fallback,
            was_reused=was_reused,
            match_similarity=resolved.matched_similarity,
            reasoning=response.get("reasoning", ""),
            raw_response={
                **response,
                "_resolved": {
                    "is_new": resolved.is_new,
                    "exact_match": resolved.exact_match,
                    "matched_similarity": resolved.matched_similarity,
                },
            },
        )

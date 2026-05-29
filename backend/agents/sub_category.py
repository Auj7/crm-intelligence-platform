"""
Sub-Category Agent — Generates standardized sub-classifications.

Unlike the Classifier Agent (fixed taxonomy), this builds vocabulary
BOTTOM-UP via the AutoDictionary:
1. LLM proposes a value
2. AutoDictionary either reuses an existing value (exact or fuzzy) or adds it
3. We track HOW the resolution happened — that signal feeds Confidence Scorer

The agent sees the current dictionary in the prompt to encourage reuse.
"""

from backend.agents.base import AgentInput, AgentOutput, BaseAgent
from backend.memory.coordinator import MemoryCoordinator
from backend.utils.logger import get_logger

log = get_logger(__name__)


class SubCategoryAgent(BaseAgent):
    """Generates standardized Sub-Categories using auto-dictionary."""

    persona_key = "classifier"
    prompt_key = "classify_sub_category"

    def __init__(self, client, memory_coordinator: MemoryCoordinator):
        super().__init__(client)
        self.memory = memory_coordinator

    def build_prompt(self, input_data: AgentInput) -> str:
        existing = self.memory.get_sub_categories_for_prompt(max_items=50)
        return self.format_template(
            sector=input_data.sector or "Unknown",
            category=input_data.category or "Unknown",
            case_info=input_data.case_text,
            existing_sub_categories=existing,
        )

    def process_output(self, response: dict, input_data: AgentInput) -> AgentOutput:
        proposed = (response.get("sub_category") or "Other").strip()

        # Resolve through the dictionary
        resolved = self.memory.resolve_sub_category(proposed)

        # Build validation signals
        was_exact = resolved.exact_match
        was_fuzzy = (not resolved.is_new and not resolved.exact_match)
        was_reused = not resolved.is_new
        was_fallback = (resolved.canonical_value == "Other")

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

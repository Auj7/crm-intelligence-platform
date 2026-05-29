"""
Classifier Agent — Sector + Category from the fixed taxonomy.

This is the FIRST agent in the pipeline. It picks from the FIXED taxonomy
(21 sectors, ~97 categories) — does NOT generate new sectors/categories.

Output (per BaseAgent):
- For each of sector & category, signals:
  - was_exact_match: LLM's output matched a taxonomy entry exactly
  - was_fuzzy_match: We had to partial-match (lower confidence signal)
  - was_fallback: Fell back to "Other" (lowest confidence signal)

These signals feed into Phase 4's ConfidenceScorer.
"""

from pydantic import BaseModel

from backend.agents.base import AgentInput, AgentOutput, BaseAgent
from backend.data.taxonomy_loader import Taxonomy
from backend.utils.logger import get_logger

log = get_logger(__name__)


class ClassifierResult(BaseModel):
    """
    Output of the classifier — contains TWO classifications (sector + category),
    each with its own validation signals.
    """
    sector: str
    category: str
    reasoning: str = ""

    # Validation signals for SECTOR
    sector_was_exact_match: bool = False
    sector_was_fuzzy_match: bool = False
    sector_was_fallback: bool = False

    # Validation signals for CATEGORY
    category_was_exact_match: bool = False
    category_was_fuzzy_match: bool = False
    category_was_fallback: bool = False

    # Raw response for debugging
    raw_response: dict = {}


class ClassifierAgent(BaseAgent):
    """Classifies a case into Sector + Category from the fixed taxonomy."""

    persona_key = "classifier"
    prompt_key = "classify_sector_category"

    def __init__(self, client, taxonomy: Taxonomy):
        super().__init__(client)
        self.taxonomy = taxonomy

        # Pre-compute formatted strings (reused across calls)
        self._sectors_text = self.taxonomy.format_sectors_for_prompt()

        # Lookup sets for fast validation
        self._valid_sectors = set(self.taxonomy.sector_names)
        self._valid_categories = set(self.taxonomy.category_names)

    # ----- Required overrides -----

    def build_prompt(self, input_data: AgentInput) -> str:
        categories_text = self.taxonomy.format_categories_for_prompt()
        few_shot = self.format_few_shot(input_data.few_shot_examples)

        return self.format_template(
            sectors_list=self._sectors_text,
            categories_list=categories_text,
            case_info=input_data.case_text,
            few_shot_examples=few_shot,
        )

    def process_output(self, response: dict, input_data: AgentInput) -> AgentOutput:
        """
        Override to return the rich ClassifierResult.

        Note: We override the parent's signature here — callers should know
        this agent returns ClassifierResult, not the base AgentOutput.
        """
        # Validate sector
        sector_raw = response.get("sector", "Other")
        sector, sec_signals = self._validate_against_set(sector_raw, self._valid_sectors)

        # Validate category
        category_raw = response.get("category", "Other")
        category, cat_signals = self._validate_against_set(category_raw, self._valid_categories)

        result = ClassifierResult(
            sector=sector,
            category=category,
            reasoning=response.get("reasoning", ""),
            sector_was_exact_match=sec_signals["exact"],
            sector_was_fuzzy_match=sec_signals["fuzzy"],
            sector_was_fallback=sec_signals["fallback"],
            category_was_exact_match=cat_signals["exact"],
            category_was_fuzzy_match=cat_signals["fuzzy"],
            category_was_fallback=cat_signals["fallback"],
            raw_response=response,
        )

        # Wrap in AgentOutput for type compatibility (combined value = "Sector | Category")
        # The pipeline knows to read the underlying ClassifierResult fields.
        # We store ClassifierResult in raw_response under a known key.
        return AgentOutput(
            value=f"{sector} | {category}",
            was_exact_match=sec_signals["exact"] and cat_signals["exact"],
            was_fuzzy_match=sec_signals["fuzzy"] or cat_signals["fuzzy"],
            was_fallback=sec_signals["fallback"] or cat_signals["fallback"],
            reasoning=result.reasoning,
            raw_response={"classifier_result": result.model_dump(), **response},
        )

    # ----- Validation helper -----

    def _validate_against_set(
        self, proposed: str, valid_set: set[str]
    ) -> tuple[str, dict]:
        """
        Validate a proposed value against a set of allowed values.

        Returns (validated_value, signals_dict).

        signals_dict has keys: exact, fuzzy, fallback (only one is True).
        """
        signals = {"exact": False, "fuzzy": False, "fallback": False}

        if not proposed:
            signals["fallback"] = True
            return "Other", signals

        proposed = proposed.strip()

        # Exact match
        if proposed in valid_set:
            signals["exact"] = True
            return proposed, signals

        # Case-insensitive exact match
        for v in valid_set:
            if v.lower() == proposed.lower():
                signals["exact"] = True
                return v, signals

        # Partial match (substring containment)
        for v in valid_set:
            if (len(proposed) > 4 and proposed.lower() in v.lower()) or \
               (len(v) > 4 and v.lower() in proposed.lower()):
                signals["fuzzy"] = True
                log.debug(f"Fuzzy match: '{proposed}' → '{v}'")
                return v, signals

        # Fallback
        signals["fallback"] = True
        log.warning(f"Invalid value '{proposed}' → 'Other'")
        return "Other", signals

    # ----- Convenience: extract ClassifierResult from AgentOutput -----

    @staticmethod
    def extract_result(output: AgentOutput) -> ClassifierResult:
        """Pull the rich ClassifierResult out of an AgentOutput's raw_response."""
        data = output.raw_response.get("classifier_result", {})
        if not data:
            # Fallback path
            return ClassifierResult(
                sector="Other", category="Other",
                sector_was_fallback=True, category_was_fallback=True,
                reasoning=output.reasoning,
            )
        return ClassifierResult(**data)

"""
Base Agent — Common interface for all classification agents.

CRITICAL DESIGN: Agents return ONLY raw values + metadata about output quality.
They do NOT compute confidence — that's the job of Phase 4's ConfidenceScorer.

Each agent:
1. Builds a prompt from a template (with placeholders)
2. Calls the LLM
3. Parses the JSON response
4. Validates the result (e.g., taxonomy membership)
5. Returns the result + signals about validation quality

These signals (was_exact_match, was_fuzzy_match, was_fallback) feed into
the Confidence Scorer in Phase 4.
"""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from backend.core.config import get_prompts
from backend.llm.client import LLMClient, LLMError
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Standard inputs and outputs
# ============================================================

class AgentInput(BaseModel):
    """Standard input for any agent."""
    case_text: str             # The case info (Entity + Case Type + Title + Desc...)
    resolution_text: str = ""  # Resolution field (for closure)

    # Context from upstream agents
    sector: str | None = None
    category: str | None = None
    sub_category: str | None = None
    root_cause: str | None = None

    # Few-shot examples from semantic memory
    few_shot_examples: list[dict] = Field(default_factory=list)


class AgentOutput(BaseModel):
    """
    Standard output from any agent.

    NOTE: No confidence field! Agents do not invent confidence.
    Validation signals below are used by Phase 4's ConfidenceScorer.
    """
    value: str                       # The main classification result

    # Output validation signals (feed into Phase 4 confidence scorer)
    was_exact_match: bool = False    # LLM output matched a known value exactly
    was_fuzzy_match: bool = False    # Had to partial-match
    was_fallback: bool = False       # Fell back to "Other" or similar
    was_reused: bool = False         # Reused from dictionary (sub_cat, root_cause)
    match_similarity: float = 0.0    # If fuzzy/reused: similarity score

    # Optional reasoning (the LLM may provide this; we do NOT trust it for confidence)
    reasoning: str = ""

    # Raw response for debugging
    raw_response: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Base Agent
# ============================================================

class BaseAgent(ABC):
    """
    Abstract base for all agents.
    Subclasses define:
      - persona_key: which persona from prompts.yaml
      - prompt_key: which prompt template to use
      - build_prompt(): fill placeholders
      - process_output(): convert LLM JSON → AgentOutput
    """

    persona_key: str = ""
    prompt_key: str = ""

    def __init__(self, client: LLMClient):
        self.client = client
        self.prompts = get_prompts()

        if not self.persona_key or not self.prompt_key:
            raise ValueError(
                f"{self.__class__.__name__} must set persona_key and prompt_key"
            )

        self.persona = self.prompts["personas"].get(self.persona_key, "")
        self.prompt_template = self.prompts["prompts"].get(self.prompt_key, "")

        if not self.prompt_template:
            raise ValueError(f"Prompt '{self.prompt_key}' not in prompts.yaml")

    # ----- Public API -----

    async def classify(self, input_data: AgentInput) -> AgentOutput:
        """Run the agent on a single case."""
        prompt = self.build_prompt(input_data)

        try:
            response_dict = await self.client.generate_json(prompt, system=self.persona)
        except LLMError as e:
            log.error(f"{self.__class__.__name__} LLM call failed: {e}")
            return self._fallback_output(error=str(e))

        try:
            return self.process_output(response_dict, input_data)
        except Exception as e:
            log.error(f"{self.__class__.__name__} parse error: {e}, response={response_dict}")
            return self._fallback_output(error=f"Parse: {e}", raw=response_dict)

    # ----- Abstract methods -----

    @abstractmethod
    def build_prompt(self, input_data: AgentInput) -> str:
        """Fill template placeholders for this case."""
        ...

    @abstractmethod
    def process_output(self, response: dict, input_data: AgentInput) -> AgentOutput:
        """Convert LLM JSON to AgentOutput, applying validation."""
        ...

    # ----- Helpers -----

    def format_template(self, **kwargs: Any) -> str:
        """Fill template safely (missing keys → empty string)."""
        class SafeDict(dict):
            def __missing__(self, key):
                return ""
        return self.prompt_template.format_map(SafeDict(**kwargs))

    @staticmethod
    def format_few_shot(examples: list[dict]) -> str:
        """Format few-shot examples as a string for the prompt."""
        if not examples:
            return "(No similar past cases found — classify from scratch)"

        lines = []
        for i, ex in enumerate(examples, 1):
            lines.append(f"Example {i}:")
            lines.append(f"  Case: {ex.get('text', '')[:200]}")
            if "sector" in ex:
                lines.append(f"  → Sector: {ex['sector']}")
            if "category" in ex:
                lines.append(f"  → Category: {ex['category']}")
            if "sub_category" in ex:
                lines.append(f"  → Sub-Category: {ex['sub_category']}")
            if "root_cause" in ex:
                lines.append(f"  → Root Cause: {ex['root_cause']}")
            lines.append("")
        return "\n".join(lines)

    def _fallback_output(self, error: str, raw: dict | None = None) -> AgentOutput:
        """Safe fallback when LLM call or parse fails."""
        return AgentOutput(
            value="Other",
            was_fallback=True,
            reasoning=f"[Fallback due to error] {error}",
            raw_response=raw or {},
        )

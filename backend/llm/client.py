"""
LLM Client — Async wrapper around Ollama with retry logic and JSON parsing.

Features:
- Async/await for concurrent calls
- Robust JSON extraction (handles ```json fences, leading text, nested objects)
- Retry with exponential backoff on transient failures
- Per-model configuration (temperature, max_tokens, seed)
- Concurrency limit via semaphore (protects GPU memory)

Usage:
    from backend.llm.client import get_primary_client
    client = get_primary_client()
    result = await client.generate_json("Classify this: ...")
"""

import asyncio
import json
import re
from functools import lru_cache

import ollama
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backend.core.config import ModelConfig, get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Exception types
# ============================================================

class LLMError(Exception):
    """Base LLM exception."""


class LLMConnectionError(LLMError):
    """Cannot reach Ollama (retry-able)."""


class LLMJSONParseError(LLMError):
    """Output is not parseable as JSON (retry-able)."""


class LLMTimeoutError(LLMError):
    """LLM call timed out (retry-able)."""


# ============================================================
# JSON extraction
# ============================================================

def extract_json(text: str) -> dict:
    """
    Robust JSON extraction from LLM output.

    Handles:
    - Pure JSON: '{"key": "value"}'
    - Fenced: '```json\\n{...}\\n```'
    - With prefix: 'Sure! Here: {...}'
    - With reasoning trail: 'Let me think... {...}'

    Raises LLMJSONParseError if no valid JSON found.
    """
    if not text:
        raise LLMJSONParseError("Empty LLM response")

    # Strategy 1: Try whole text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract from ```json fences
    fence = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 3: Find first balanced {...} block
    start = text.find("{")
    if start == -1:
        raise LLMJSONParseError(f"No JSON object found: {text[:200]}")

    depth = 0
    end = -1
    in_string = False
    escape = False

    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end == -1:
        raise LLMJSONParseError(f"Unbalanced braces: {text[:200]}")

    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError as e:
        raise LLMJSONParseError(
            f"Failed to parse extracted JSON: {e}\nExtracted: {text[start:end][:300]}"
        ) from e


# ============================================================
# LLM Client
# ============================================================

class LLMClient:
    """Async client for one Ollama model with its own config + semaphore."""

    def __init__(self, model_config: ModelConfig, max_concurrent: int = 4):
        settings = get_settings()
        self.model_name = model_config.name
        self.config = model_config
        self.base_url = settings.llm.base_url
        self.timeout = settings.llm.timeout_seconds

        self.client = ollama.AsyncClient(host=self.base_url, timeout=self.timeout)
        self._semaphore = asyncio.Semaphore(max_concurrent)
        log.info(f"✓ LLM client: {self.model_name} (concurrency={max_concurrent})")

    # ----- Public API -----

    async def generate(self, prompt: str, system: str | None = None) -> str:
        """Generate raw text."""
        async with self._semaphore:
            return await self._call_with_retry(prompt, system)

    async def generate_json(self, prompt: str, system: str | None = None) -> dict:
        """Generate and parse JSON."""
        raw = await self.generate(prompt, system)
        return extract_json(raw)

    async def generate_json_batch(
        self,
        prompts: list[str],
        system: str | None = None,
    ) -> list[dict | None]:
        """Generate JSON for many prompts concurrently. None for failures."""
        async def safe(p: str) -> dict | None:
            try:
                return await self.generate_json(p, system)
            except LLMError as e:
                log.warning(f"Batch item failed: {e}")
                return None

        return await asyncio.gather(*[safe(p) for p in prompts])

    async def health_check(self) -> bool:
        """Verify model is available and responsive."""
        try:
            response = await self.client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": 'Reply with: {"ok": true}'}],
                options={"temperature": 0, "num_predict": 20},
                format="json",
            )
            data = extract_json(response["message"]["content"])
            return data.get("ok") is True
        except Exception as e:
            log.error(f"Health check failed for {self.model_name}: {e}")
            return False

    # ----- Internal -----

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((LLMConnectionError, LLMTimeoutError, LLMJSONParseError)),
        reraise=True,
    )
    async def _call_with_retry(self, prompt: str, system: str | None) -> str:
        """Make an Ollama call with retry on transient errors."""
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            options = {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "num_predict": self.config.max_tokens,
            }
            if self.config.seed is not None:
                options["seed"] = self.config.seed

            response = await self.client.chat(
                model=self.model_name,
                messages=messages,
                options=options,
                format="json",  # Native JSON mode for Qwen 2.5
            )
            return response["message"]["content"]

        except asyncio.TimeoutError as e:
            raise LLMTimeoutError(f"Timeout calling {self.model_name}") from e
        except ConnectionError as e:
            raise LLMConnectionError(f"Cannot reach Ollama: {e}") from e
        except Exception as e:
            err = str(e).lower()
            if any(k in err for k in ("connection", "timeout", "network", "refused")):
                raise LLMConnectionError(str(e)) from e
            raise LLMError(f"LLM call failed: {e}") from e


# ============================================================
# Cached client accessors
# ============================================================

@lru_cache(maxsize=1)
def get_primary_client() -> LLMClient:
    """Primary classification model (Qwen 2.5 32B)."""
    settings = get_settings()
    return LLMClient(
        model_config=settings.llm.primary_model,
        max_concurrent=settings.llm.max_concurrent_requests,
    )


@lru_cache(maxsize=1)
def get_reasoning_client() -> LLMClient:
    """Reasoning model for root cause analysis (DeepSeek-R1)."""
    settings = get_settings()
    return LLMClient(
        model_config=settings.llm.reasoning_model,
        max_concurrent=settings.llm.max_concurrent_requests,
    )


# ============================================================
# Quick test (requires Ollama running)
# ============================================================

if __name__ == "__main__":
    async def main():
        print("Testing LLM Client...\n")
        client = get_primary_client()
        print(f"Model: {client.model_name}")

        print("\nHealth check...")
        ok = await client.health_check()
        print(f"  {'✓' if ok else '✗'} Health: {ok}")

        if not ok:
            print("\n⚠ Ollama not running or model not pulled")
            print(f"  ollama serve")
            print(f"  ollama pull {client.model_name}")
            return

        print("\nClassification test...")
        result = await client.generate_json(
            'Classify sentiment of: "I am very happy with the service!". '
            'Reply JSON: {"sentiment": "...", "magnitude": "low|medium|high"}'
        )
        print(f"  Result: {result}")
        print("\n✅ LLM Client OK")

    asyncio.run(main())

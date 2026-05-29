"""
Configuration Loader — Loads and validates settings from YAML.

Uses Pydantic to catch configuration errors at load time, not runtime.

Usage:
    from backend.core.config import get_settings, get_prompts
    settings = get_settings()
    print(settings.llm.primary_model.name)
"""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


# ============================================================
# Pydantic Schemas
# ============================================================

class ProjectConfig(BaseModel):
    name: str
    version: str
    language: str


class ModelConfig(BaseModel):
    name: str
    temperature: float = 0.1
    max_tokens: int = 512
    top_p: float = 0.9
    seed: int | None = None


class EmbeddingConfig(BaseModel):
    name: str
    dimension: int = 1024
    max_seq_length: int = 8192
    device: str = "cuda"
    batch_size: int = 32


class RerankerConfig(BaseModel):
    name: str
    device: str = "cuda"
    batch_size: int = 16


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    timeout_seconds: int = 120
    primary_model: ModelConfig
    reasoning_model: ModelConfig
    embedding_model: EmbeddingConfig
    reranker_model: RerankerConfig
    max_concurrent_requests: int = 4


class PatternCacheConfig(BaseModel):
    enabled: bool = True
    db_path: str
    hash_algorithm: str = "xxh64"
    normalize_text: bool = True
    max_entries: int = 10_000_000


class SemanticMemoryConfig(BaseModel):
    enabled: bool = True
    db_path: str
    similarity_threshold_exact: float = 0.92
    similarity_threshold_few_shot: float = 0.75
    top_k_examples: int = 5
    rerank: bool = True


class DictionaryConfig(BaseModel):
    enabled: bool = True
    db_path: str
    auto_merge: bool = True
    merge_threshold: float = 0.88
    min_frequency_to_keep: int = 2


class MemoryConfig(BaseModel):
    pattern_cache: PatternCacheConfig
    semantic_memory: SemanticMemoryConfig
    dictionary: DictionaryConfig


class ConfidenceConfig(BaseModel):
    high_threshold: float = 0.85
    medium_threshold: float = 0.65
    review_threshold: float = 0.70


class RetryConfig(BaseModel):
    max_attempts: int = 2
    retry_below_confidence: float = 0.55


class ClassificationConfig(BaseModel):
    confidence: ConfidenceConfig
    retry: RetryConfig


class ClosureRulesConfig(BaseModel):
    min_chars_for_evaluation: int = 15
    auto_no_markers: list[str] = Field(default_factory=list)
    auto_no_patterns: list[str] = Field(default_factory=list)
    auto_partial_patterns: list[str] = Field(default_factory=list)
    short_resolution_max_chars: int = 25


class InputFields(BaseModel):
    info_field: str = "info"
    resolution_field: str = "Resolution"
    case_id_field: str = "Case ID"


class OutputColumns(BaseModel):
    sector: str = "Sector"
    category: str = "Category"
    sub_category: str = "Sub Category"
    root_cause: str = "Case Root Cause"
    confidence: str = "AI Confidence"
    closure: str = "Sufficient Closure"


class OutputMetadata(BaseModel):
    enabled: bool = True
    columns: dict[str, str] = Field(default_factory=dict)


class BatchConfig(BaseModel):
    size: int = 32
    parallel_batches: int = 4
    checkpoint_every: int = 1000


class DataConfig(BaseModel):
    input_fields: InputFields
    output_columns: OutputColumns
    output_metadata: OutputMetadata
    batch: BatchConfig


class PathsConfig(BaseModel):
    taxonomy_source: str
    taxonomy_json: str
    inputs_dir: str
    outputs_dir: str
    cache_dir: str
    vectors_dir: str
    logs_dir: str


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file_logging: bool = True
    console_logging: bool = True
    rotation: str = "100 MB"
    retention: str = "30 days"


class UIConfig(BaseModel):
    page_title: str = "CRM Intelligence Dashboard"
    port: int = 8501
    theme: str = "auto"
    max_upload_size_mb: int = 500


class Settings(BaseModel):
    project: ProjectConfig
    llm: LLMConfig
    memory: MemoryConfig
    classification: ClassificationConfig
    closure_rules: ClosureRulesConfig
    data: DataConfig
    paths: PathsConfig
    logging: LoggingConfig
    ui: UIConfig


# ============================================================
# Loaders
# ============================================================

def _project_root() -> Path:
    """Return absolute path to project root."""
    return Path(__file__).resolve().parent.parent.parent


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings from config/settings.yaml."""
    settings_path = _project_root() / "config" / "settings.yaml"
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")

    with open(settings_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Settings(**raw)


@lru_cache(maxsize=1)
def get_prompts() -> dict:
    """Load and cache prompt templates."""
    prompts_path = _project_root() / "config" / "prompts.yaml"
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")

    with open(prompts_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_absolute_path(relative_path: str) -> Path:
    """Convert project-relative path to absolute."""
    return _project_root() / relative_path


def reload_settings() -> Settings:
    """Force-reload settings after editing config files."""
    get_settings.cache_clear()
    get_prompts.cache_clear()
    return get_settings()


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("Loading settings...")
    s = get_settings()
    print(f"✓ Project: {s.project.name} v{s.project.version}")
    print(f"✓ Primary LLM: {s.llm.primary_model.name}")
    print(f"✓ Reasoning LLM: {s.llm.reasoning_model.name}")
    print(f"✓ Embedding: {s.llm.embedding_model.name}")
    print(f"✓ Closure rules loaded: {len(s.closure_rules.auto_no_markers)} markers, "
          f"{len(s.closure_rules.auto_partial_patterns)} partial patterns")

    print("\nLoading prompts...")
    p = get_prompts()
    print(f"✓ {len(p['prompts'])} prompt templates")
    print(f"✓ Personas: {list(p['personas'].keys())}")

    print("\n✅ Configuration loaded successfully!")

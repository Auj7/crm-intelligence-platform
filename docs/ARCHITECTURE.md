# Architecture Guide

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    CRM Intelligence                          │
│  Local Multi-Agent Classification with Composite Confidence │
└─────────────────────────────────────────────────────────────┘

INPUT:                          OUTPUT:
┌──────────────────┐           ┌──────────────────────┐
│  CRM Excel/CSV   │  ──────►  │  Original cols +     │
│  • info (text)   │           │  • Sector            │
│  • Resolution    │           │  • Category          │
│  • [other cols]  │           │  • Sub Category      │
└──────────────────┘           │  • Case Root Cause   │
                               │  • AI Confidence     │
                               │  • Sufficient Closure│
                               └──────────────────────┘
```

## Processing Pipeline (Per Case)

```
                  ┌─────────────────────┐
                  │   Case Info Text    │
                  └──────────┬──────────┘
                             │
              ┌──────────────▼──────────────┐
              │   MEMORY LOOKUP (3 tiers)   │
              ├─────────────────────────────┤
              │ Tier 1: Pattern Cache (Hash)│
              │ Tier 2: Semantic (Vector)   │
              │ Tier 3: Auto-Dictionary     │
              └──────────┬──────────────────┘
                         │
                ┌────────┴────────┐
                │                 │
        Cache Hit?            Cache Miss
                │                 │
                ▼                 ▼
       Use cached result    ┌─────────────┐
       (re-judge closure)   │  Classifier │ (Sector + Category)
                            │   Agent     │
                            └──────┬──────┘
                                   │
                  ┌────────────────┼─────────────────┐
                  │ PARALLEL EXECUTION                │
                  ▼                ▼                  ▼
         ┌────────────┐   ┌────────────┐   ┌─────────────────┐
         │  SubCat    │   │ Root Cause │   │ Closure Coord.  │
         │  Agent     │   │ Agent      │   │ (Rules → LLM)   │
         └─────┬──────┘   └─────┬──────┘   └──────┬──────────┘
               │                │                  │
               └────────────────┼──────────────────┘
                                │
                                ▼
              ┌────────────────────────────────┐
              │   CONFIDENCE SCORER            │
              │   (6 sources per column)       │
              ├────────────────────────────────┤
              │ 1. Embedding similarity        │
              │ 2. Taxonomy match strength     │
              │ 3. Historical consistency      │
              │ 4. LLM agreement               │
              │ 5. Output validation           │
              │ 6. Rule checks                 │
              └──────────────┬─────────────────┘
                             │
                             ▼
              ┌────────────────────────────────┐
              │   FINAL CLASSIFICATION         │
              │   (with composite confidence)  │
              └──────────────┬─────────────────┘
                             │
                             ▼
              ┌────────────────────────────────┐
              │   WRITE BACK TO MEMORY         │
              │   (all 3 tiers + dictionaries) │
              └────────────────────────────────┘
```

## Key Design Principles

### 1. Composite Confidence (NOT LLM-claimed)

**Problem**: LLMs are systematically overconfident. They write `"confidence": 0.95`
even when wrong.

**Solution**: Compute confidence from 6 objective sources:

| Source | What it measures | Where it comes from |
|---|---|---|
| Embedding Similarity | Distance to past similar cases | LanceDB vector search |
| Taxonomy Match Strength | Did LLM pick a known value? | `was_exact_match` / `was_fuzzy_match` |
| Historical Consistency | Do similar past cases agree? | Few-shot examples agreement |
| LLM Agreement | Cross-source consensus | Output vs top few-shot |
| Output Validation | Well-formed? Allowed values? | `was_fallback` flag |
| Rule Checks | Domain-specific sanity | Length, format, rules |

Final score = **weighted geometric mean** (penalizes weak links).

### 2. Rule-Based Closure (NOT LLM-only)

**Problem**: Calling LLM for every closure judgment is slow and unreliable for
obvious cases.

**Solution**: 5-layer rules engine that handles 40-60% of cases instantly:

| Rule | Decision | Confidence |
|---|---|---|
| Empty/null | No | 1.00 |
| Placeholder ("-", "N/A") | No | 1.00 |
| Single-word admin ("Closed", "Done") | No | 0.95 |
| Transfer ("transferred to", "تم التحويل") | Partial | 0.92 |
| Too-short text (<15 chars) | No | 0.85 |
| _All others_ | → LLM | varies |

Bilingual (English + Arabic patterns).

### 3. Three-Tier Memory

Speeds up monthly batches by learning from every run:

| Tier | Mechanism | Speed | Hit Rate |
|---|---|---|---|
| 1: Pattern Cache | xxh64 hash | <1ms | ~50% by month 3 |
| 2: Semantic Memory | BGE-M3 vectors | ~20ms | ~35% by month 3 |
| 3: Auto-Dictionary | Fuzzy match | included above | (vocabulary) |

System gets faster AND more accurate without retraining.

## Module Map

```
backend/
├── core/
│   ├── config.py           # Pydantic-validated YAML settings
│   ├── pipeline.py         # ClassificationPipeline (orchestrator)
│   └── batch_processor.py  # BatchProcessor (500K+ rows, checkpointing)
│
├── memory/
│   ├── pattern_cache.py    # Tier 1: SQLite + xxhash
│   ├── semantic_memory.py  # Tier 2: LanceDB + BGE-M3
│   ├── dictionary.py       # Tier 3: Auto-built vocabulary
│   └── coordinator.py      # Single entry point for memory ops
│
├── llm/
│   ├── client.py           # Ollama async client + retry + JSON parsing
│   └── embeddings.py       # BGE-M3 + Reranker (lazy singletons)
│
├── agents/
│   ├── base.py             # BaseAgent + AgentInput/Output
│   ├── classifier.py       # Sector + Category (fixed taxonomy)
│   ├── sub_category.py     # Sub-Category (auto-dict)
│   ├── root_cause.py       # Root Cause (DeepSeek-R1)
│   ├── closure_judge.py    # LLM closure judge (ambiguous cases only)
│   ├── closure_rules.py    # 5-layer deterministic rules ⭐
│   ├── closure_coordinator.py  # Rules → LLM fallback
│   └── confidence_scorer.py    # 6-source confidence ⭐
│
├── data/
│   ├── taxonomy_loader.py  # .docx → JSON parser
│   └── file_io.py          # Polars-based Excel/CSV I/O
│
└── utils/
    └── logger.py           # Loguru with UTF-8 + bilingual support
```

## Concurrency Model

```
BatchProcessor (top level)
  │
  ├─ Semaphore(batch_size × parallel_batches)
  │
  ├─ For each batch of N cases:
  │     │
  │     ├─ asyncio.gather(N case tasks)
  │     │
  │     │  Each task:
  │     │   ├─ Memory lookup (sync, fast)
  │     │   ├─ Classifier agent (await LLM)
  │     │   └─ asyncio.gather(
  │     │        SubCat, RootCause, Closure  ← parallel
  │     │      )
  │     │
  │     └─ Aggregate confidence (sync)
  │
  └─ Checkpoint every M cases
```

Per-model semaphores (in `LLMClient`) prevent GPU OOM by capping concurrent
calls per model.

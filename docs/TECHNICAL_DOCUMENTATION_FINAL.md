# CRM Intelligence Platform
## Technical & Operational Documentation

**Version:** 1.0  
**Status:** Validated in local environment  
**Audience:** Internal technical, data, and operations teams  
**Scope:** CRM case classification, enrichment, confidence scoring, and local batch processing

---

## 1. Purpose

The CRM Intelligence Platform is a local Python application that processes CRM case files and enriches each record with structured classification and closure-quality outputs.

The system was built to support CRM analysis where case descriptions and resolutions may contain Arabic, English, or mixed-language text. It avoids cloud AI dependency during normal operation by using locally hosted models through Ollama.

---

## 2. Implemented Outputs

For each input row, the system appends:

| Field | Description |
|---|---|
| Sector | Taxonomy-based high-level classification |
| Category | Taxonomy-based detailed classification |
| Sub Category | Standardized generated sub-classification |
| Case Root Cause | Short generated label describing the likely cause |
| AI Confidence | Composite confidence score calculated by system logic |
| Sufficient Closure | Yes / No / Partial closure-quality assessment |

Optional audit metadata can also be written based on configuration.

---

## 3. Code Structure

```text
backend/
├── agents/
│   ├── classifier.py             # Sector and Category classification
│   ├── sub_category.py           # Sub Category generation and dictionary reuse
│   ├── root_cause.py             # Root Cause generation
│   ├── closure_rules.py          # Deterministic closure rules
│   ├── closure_judge.py          # LLM-based closure judgement
│   ├── closure_coordinator.py    # Rules-first closure orchestration
│   └── confidence_scorer.py      # Independent confidence calculation
├── core/
│   ├── config.py                 # YAML settings and prompt loading
│   ├── pipeline.py               # Per-case orchestration
│   └── batch_processor.py        # File-level processing and checkpointing
├── data/
│   ├── file_io.py                # Read, validate, and write input/output files
│   └── taxonomy_loader.py        # Taxonomy document parsing and loading
├── llm/
│   ├── client.py                 # Ollama JSON generation client
│   └── embeddings.py             # Embedding model interface
└── memory/
    ├── coordinator.py            # Memory routing facade
    ├── pattern_cache.py          # Exact-match cache
    ├── semantic_memory.py        # Vector memory
    └── dictionary.py             # Auto-learning dictionaries
```

---

## 4. Processing Design

The pipeline is implemented in `backend/core/pipeline.py`.

For each case:

1. `MemoryCoordinator.lookup()` checks whether the case already exists in memory.
2. Exact cache or high-similarity semantic matches are reused.
3. Moderate semantic matches are passed as few-shot examples.
4. `ClassifierAgent` assigns Sector and Category from the taxonomy.
5. Sub Category, Root Cause, and Closure are processed concurrently.
6. `ConfidenceScorer` calculates per-column and overall confidence.
7. Results above the configured memory threshold are stored for future reuse.
8. Final outputs are returned to the batch processor or API caller.

---

## 5. Batch Processing

Batch execution is implemented in `backend/core/batch_processor.py`.

Supported behavior:

- Read full input file.
- Validate required columns.
- Preserve all source columns.
- Process rows in configured batches.
- Run asynchronous case-level tasks.
- Save checkpoints at configured intervals.
- Resume from checkpoint after interruption.
- Append output and metadata columns.
- Write output in the selected file format.

Checkpoint files are stored under the configured cache directory.

---

## 6. File Handling

Implemented in `backend/data/file_io.py`.

Supported formats:

- Excel: `.xlsx`, `.xlsm`, `.xls`
- CSV / TSV: `.csv`, `.tsv`
- Parquet: `.parquet`

The system resolves configured input columns case-insensitively when possible. The main case information field is required. The resolution field is optional.

---

## 7. Memory Architecture

Implemented in `backend/memory/`.

| Component | Function | Storage |
|---|---|---|
| Pattern Cache | Normalized text hash lookup for repeated cases | SQLite |
| Semantic Memory | Similarity search using embeddings | LanceDB |
| Auto-Dictionary | Reuse and standardization of generated labels | SQLite |

The memory coordinator controls routing and hides implementation details from the pipeline.

---

## 8. Confidence Framework

Confidence is calculated in `backend/agents/confidence_scorer.py`.

The LLM does not provide confidence values. Agents return classification values and validation signals only.

The confidence scorer uses signals such as:

- embedding similarity,
- taxonomy exact/fuzzy/fallback match,
- consistency with similar previous cases,
- agreement with semantic examples,
- output validation,
- rule checks.

The system produces:

- per-column confidence,
- overall confidence,
- tier label,
- review flag,
- detailed breakdown when metadata is enabled.

---

## 9. Closure Logic

Closure assessment is handled by:

- `closure_rules.py`
- `closure_judge.py`
- `closure_coordinator.py`

The coordinator applies deterministic rules first. Rules cover:

- empty resolution,
- placeholder values,
- administrative-only closure text,
- transfer or escalation wording,
- very short resolution text.

Only cases that are not resolved by rules are sent to the LLM closure judge.

---

## 10. Configuration

Main configuration:

```text
config/settings.yaml
```

Prompt templates:

```text
config/prompts.yaml
```

Key configurable areas:

- Ollama endpoint,
- model names,
- embedding model,
- memory thresholds,
- closure rules,
- confidence thresholds,
- input and output column names,
- batch size,
- checkpoint interval,
- local data paths,
- logging settings,
- Streamlit settings.

---

## 11. Interfaces

### Streamlit UI

Entry point:

```bash
streamlit run ui/app.py
```

Provides file upload, validation, processing, progress display, and output download.

### CLI

Entry point:

```bash
python scripts/run_classification.py data/inputs/your_file.xlsx
```

Useful for scheduled or repeatable processing.

### Python API

The main API entry point is `get_pipeline()` from `backend.core.pipeline`.

---

## 12. Testing

The repository includes 43 tests across 5 phases:

| Phase | Coverage |
|---|---|
| Phase 1 | Imports, configuration, prompts, logger, directories, taxonomy |
| Phase 2 | Pattern cache, semantic memory, dictionaries, memory workflow |
| Phase 3 | JSON handling, agent models, classifier validation, prompt safety |
| Phase 4 | Closure rules, confidence scoring, no LLM-generated confidence |
| Phase 5 | File inspection, validation, checkpointing, batch stats, CLI availability |

Run:

```bash
python -m tests.run_all_tests
```

The application was reported as successfully executed in a local environment, with all tests passing.

---

## 13. Operational Procedure

Recommended run procedure:

1. Confirm Ollama is running.
2. Confirm required models are available.
3. Activate the Python environment.
4. Confirm `config/settings.yaml` matches the input file columns.
5. Place source files in the configured input directory.
6. Run the Streamlit UI or CLI.
7. Review warning and low-confidence rows.
8. Archive the enriched output and relevant logs.
9. Back up cache, vector, and dictionary files if memory continuity is required.

---

## 14. Security and Data Handling

The core application is designed for local processing:

- Source files stay on the local machine.
- LLM calls go to the configured local Ollama endpoint.
- Cache, dictionary, vector, output, and log files are stored locally.
- No external AI API is required by the implemented core pipeline.

Recommended controls:

- restrict access to the project and data folders,
- apply disk encryption,
- define backup and retention rules,
- mask or remove sensitive personal data when required,
- review generated outputs before external circulation.

---

## 15. Practical Limitations

- The system requires a valid taxonomy and correctly configured input columns.
- Output quality depends on the selected local models.
- Hardware capacity affects speed, especially for large models and large files.
- First-time runs will not benefit from mature memory.
- Semantic memory and auto-dictionaries should be reviewed periodically.
- Confidence scoring supports review prioritization but does not eliminate the need for human validation.

---

## 16. Future Enhancements

Potential next steps:

- reporting dashboard over enriched CRM outputs,
- controlled feedback workflow for analyst corrections,
- improved dictionary review interface,
- scheduled batch execution,
- role-based access controls,
- API service layer for CRM integration,
- packaged deployment scripts for internal IT use.

---

## 17. Summary

The implemented application provides a working local workflow for CRM classification and enrichment. The strongest engineering components are:

- modular multi-agent pipeline,
- rules-first closure logic,
- independent confidence scoring,
- reusable memory architecture,
- checkpointed batch processing,
- Streamlit and CLI interfaces,
- automated test coverage.

The system is suitable for controlled internal use after configuration, data validation, and operational review by the responsible team.


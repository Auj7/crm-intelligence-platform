# CRM Intelligence Platform

A fully local Python application for classifying CRM case records and enriching them with structured analytical outputs.

The platform is designed for organizations that need to process CRM records containing Arabic, English, or mixed-language text while keeping data inside the local environment. It combines deterministic rules, local LLM agents, semantic memory, caching, and a traceable confidence-scoring layer.

---

## 1. What the System Does

The application reads CRM datasets and appends the following output fields:

| Output Field | Description |
|---|---|
| Sector | High-level classification selected from a controlled taxonomy |
| Category | Detailed classification selected from the taxonomy |
| Sub Category | Standardized sub-classification supported by an auto-learning dictionary |
| Case Root Cause | Short root-cause label generated from the case context |
| AI Confidence | Composite confidence score computed from measurable signals |
| Sufficient Closure | Yes / No / Partial assessment of whether the resolution addresses the case |

The original input columns are preserved, and the enriched fields are appended to the output file.

---

## 2. Main Capabilities

- Local CRM case classification using Ollama-hosted language models.
- Arabic and English text handling.
- Fixed taxonomy classification for Sector and Category.
- Auto-learning dictionaries for Sub Category and Case Root Cause.
- Rules-first closure assessment before using the LLM.
- Six-source confidence scoring calculated outside the LLM.
- Three-tier memory lookup using exact cache, semantic memory, and few-shot examples.
- Batch processing with checkpoint and resume support.
- Streamlit web interface.
- Command-line processing.
- Python API for direct integration.
- Automated validation through 43 tests across 5 test phases.

---

## 3. Architecture Overview

```text
crm-intelligence/
├── backend/
│   ├── agents/        # Classifier, sub-category, root-cause, closure, confidence logic
│   ├── core/          # Pipeline, configuration, batch processing
│   ├── data/          # File I/O and taxonomy loading
│   ├── llm/           # Ollama client and embedding model interface
│   ├── memory/        # Pattern cache, semantic memory, auto-dictionary
│   └── utils/         # Logging and shared utilities
├── config/            # YAML configuration and prompt templates
├── docs/              # Supporting user and architecture documentation
├── scripts/           # CLI and setup scripts
├── tests/             # Automated test suite
├── ui/                # Streamlit application
└── data/              # Runtime input, output, cache, vector, taxonomy, and log folders
```

---

## 4. Processing Flow

For each case, the pipeline follows this sequence:

1. Search memory for a previous matching case.
2. If an exact cache or high-similarity semantic match exists, reuse the stored classification.
3. If only moderate semantic matches exist, pass them to the LLM as few-shot examples.
4. Classify Sector and Category using the fixed taxonomy.
5. Run Sub Category, Root Cause, and Closure assessment in parallel.
6. Calculate confidence using the independent Confidence Scorer.
7. Write eligible results back to memory for future reuse.
8. Append final outputs and audit metadata to the result file.

---

## 5. Confidence Scoring

The system does not ask the LLM to generate confidence values.

Confidence is calculated by `backend/agents/confidence_scorer.py` using measurable signals such as:

- embedding similarity,
- taxonomy match strength,
- historical consistency,
- agreement with similar cases,
- output validation,
- rule checks.

The final confidence is shown as a formatted score and tier, with a review flag when a result falls below the configured review threshold.

---

## 6. Closure Assessment

Closure is handled through a rules-first design:

1. Deterministic rules check empty values, placeholders, short responses, administrative-only closures, and transfer/escalation language.
2. Only unresolved cases are sent to the Closure Judge Agent.
3. The final result is one of: `Yes`, `No`, or `Partial`.

This keeps obvious closure decisions consistent and avoids unnecessary LLM calls.

---

## 7. Memory System

The memory layer contains three supporting components:

| Layer | Purpose | Storage |
|---|---|---|
| Pattern Cache | Reuses exact normalized case matches | SQLite |
| Semantic Memory | Finds similar cases using embeddings | LanceDB |
| Auto-Dictionary | Standardizes generated sub-categories and root causes | SQLite |

Memory improves consistency over time by reusing previous classifications and reducing repeated LLM work.

---

## 8. Supported Input Formats

The file I/O layer supports:

- `.xlsx`
- `.xlsm`
- `.xls`
- `.csv`
- `.tsv`
- `.parquet`

The system validates the required input column configured in `config/settings.yaml`. The resolution column is optional; if it is missing, closure handling defaults to rule-based behavior.

---

## 9. Configuration

Main configuration is managed in:

```text
config/settings.yaml
```

Common settings include:

- local Ollama endpoint,
- primary and reasoning model names,
- embedding model settings,
- memory thresholds,
- input column names,
- output column names,
- confidence thresholds,
- closure rule patterns,
- batch size and checkpoint frequency,
- runtime folders.

Prompt templates are managed in:

```text
config/prompts.yaml
```

---

## 10. Installation

### Requirements

- Python 3.11 or higher
- Ollama installed and running
- Required local models pulled in Ollama
- Python dependencies installed from `requirements.txt`

### Setup

```bash
git clone <repository-url>
cd crm-intelligence
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Pull the configured Ollama models, for example:

```bash
ollama pull qwen2.5:32b-instruct-q4_K_M
ollama pull deepseek-r1:32b-qwen-distill-q4_K_M
```

---

## 11. Running the Application

### Streamlit UI

```bash
streamlit run ui/app.py
```

The UI provides:

- file upload,
- file validation,
- processing controls,
- progress tracking,
- result browsing,
- output download.

### Command Line

```bash
python scripts/run_classification.py data/inputs/your_file.xlsx
```

Optional output path:

```bash
python scripts/run_classification.py data/inputs/your_file.xlsx --output data/outputs/result.xlsx
```

Disable checkpoint resume:

```bash
python scripts/run_classification.py data/inputs/your_file.xlsx --no-resume
```

---

## 12. Python API Example

```python
import asyncio
from backend.core.pipeline import get_pipeline

async def main():
    pipeline = get_pipeline()
    result = await pipeline.process_case(
        info_field="Customer cannot login to the mobile application",
        resolution_field="Password was reset and access was verified"
    )

    print(result.sector)
    print(result.category)
    print(result.sub_category)
    print(result.root_cause)
    print(result.confidence)
    print(result.closure)

asyncio.run(main())
```

---

## 13. Testing

Run the full test suite:

```bash
python -m tests.run_all_tests
```

The current project contains 43 automated tests covering:

- configuration loading,
- taxonomy loading,
- file validation,
- pattern cache,
- semantic memory,
- auto-dictionary,
- LLM client behavior,
- agent output validation,
- closure rules,
- confidence scoring,
- pipeline imports,
- batch statistics,
- checkpoint handling,
- CLI availability.

---

## 14. Data Privacy

The application is designed for local execution.

During normal operation:

- CRM files are processed locally.
- Cache and memory files are stored locally.
- Vector data is stored locally.
- LLM calls are made to the local Ollama endpoint.
- No cloud AI API is required by the core pipeline.

Organizations should still apply their own controls for:

- access permissions,
- disk encryption,
- backup policy,
- handling of personally identifiable information,
- audit and retention requirements.

---

## 15. Known Limitations

- Output quality depends on the configured local models and the taxonomy quality.
- Large files require sufficient CPU, RAM, storage, and preferably GPU acceleration.
- The first run has limited memory benefit because cache and semantic memory are still empty.
- Auto-learned dictionaries should be reviewed periodically to maintain naming quality.
- Input files must contain the configured case information column.
- The confidence score is a decision-support indicator, not a substitute for human review in sensitive cases.

---

## 16. License

Add the applicable license file and license terms before publishing the repository.


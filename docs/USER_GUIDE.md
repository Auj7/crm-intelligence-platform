# User Guide

## Getting Started

### 1. Installation

```bash
# Linux / Mac
bash scripts/bootstrap.sh

# Windows
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

The bootstrap script:
1. Creates Python venv
2. Installs all packages
3. Checks for Ollama
4. Pulls Qwen 2.5 32B + DeepSeek-R1 32B (~40GB total)
5. Builds taxonomy from your `.docx`

### 2. Place Your Files

```
crm-intelligence/
├── data/
│   ├── taxonomy/
│   │   └── CRM_Taxonomy_Dictionary.docx   ← already there
│   └── inputs/
│       └── your_crm_file.xlsx              ← place here
```

## Running Classifications

### Option A: Streamlit Web UI (recommended)

```bash
streamlit run ui/app.py
```

Opens at `http://localhost:8501`. Four tabs:
- **Upload** — drag your file, see preview + validation
- **Process** — run with live progress
- **View Results** — browse outputs, filter, download
- **About** — system info

### Option B: Command Line

```bash
# Basic
python scripts/run_classification.py data/inputs/cases.xlsx

# With custom output
python scripts/run_classification.py data/inputs/cases.xlsx -o custom.xlsx

# Skip confirmation prompt
python scripts/run_classification.py data/inputs/cases.xlsx --yes

# Don't resume from checkpoint
python scripts/run_classification.py data/inputs/cases.xlsx --no-resume
```

### Option C: Jupyter Notebook

```bash
jupyter notebook notebooks/01_explore.ipynb
```

Best for: testing single cases, inspecting memory, experimenting.

### Option D: Python API

```python
import asyncio
from backend.core.pipeline import get_pipeline

async def main():
    pipeline = get_pipeline()
    result = await pipeline.process_case(
        info_field="Customer cannot login to mobile app",
        resolution_field="Reset password",
    )
    print(result.sector)        # → "Digital Government & e-Services"
    print(result.confidence)    # → "92% [High] · Sec:95 Cat:90 ..."

asyncio.run(main())
```

## Understanding the AI Confidence Column

Example: `87% [High] · Sec:95 Cat:88 SubC:82 Cause:78 Close:92`

- `87%` — overall composite score
- `[High]` — tier (High ≥ 85%, Medium ≥ 65%, Low < 65%)
- `⚠` (if present) — at least one column below review threshold
- Breakdown per column: Sec / Cat / SubC / Cause / Close (each 0-100)

The score is computed from 6 objective sources, NOT from the LLM's claim.
See `docs/ARCHITECTURE.md` for details.

## Understanding the Sufficient Closure Column

| Value | Meaning |
|---|---|
| `Yes` | Resolution clearly addresses the issue |
| `Partial` | Addresses part / transferred / interim step |
| `No` | Empty / vague / administrative-only closure |

**Decided by:**
- **Rules** (40-60% of cases) — deterministic, instant
- **LLM** (ambiguous cases only) — judges based on case context

## Editing Configuration

All settings in `config/settings.yaml`. Common edits:

### Change input column names
```yaml
data:
  input_fields:
    info_field: "case_description"        # if your column is named differently
    resolution_field: "fix_notes"
```

### Adjust confidence thresholds
```yaml
classification:
  confidence:
    high_threshold: 0.90      # stricter = more "Medium" cases
    medium_threshold: 0.70
    review_threshold: 0.75    # any column below this → flag for review
```

### Add closure rule markers
```yaml
closure_rules:
  auto_no_markers:
    - ""
    - "n/a"
    - "your_new_marker"      # add to skip LLM for more cases
  auto_partial_patterns:
    - "transferred to"
    - "your_new_pattern"
```

### Change model
```yaml
llm:
  primary_model:
    name: "qwen2.5:72b-instruct-q4_K_M"   # bigger model
```

After editing, restart the app for changes to take effect.

## Editing Prompts

All prompts in `config/prompts.yaml`. You can iterate on prompt wording
without touching code.

**IMPORTANT**: Do NOT add `"confidence":` fields to the JSON output specs.
The system is designed to NEVER trust LLM-reported confidence.

## Resuming Interrupted Jobs

If a long job is interrupted (Ctrl+C, crash), it can resume automatically:

```bash
python scripts/run_classification.py data/inputs/cases.xlsx
# Output: "Resuming from row 12,450, with 12,450 results so far"
```

Checkpoints saved to `data/cache/checkpoints/`. Pass `--no-resume` to start fresh.

## Memory Management

The system learns and grows. To inspect:

```bash
python -c "from backend.memory.coordinator import MemoryCoordinator; import json; print(json.dumps(MemoryCoordinator().stats(), indent=2, default=str))"
```

To **clear memory** (start fresh):

```bash
python -c "from backend.memory.coordinator import MemoryCoordinator; MemoryCoordinator().clear_all()"
```

⚠️ Clearing memory means losing all learned vocabulary. Subsequent runs will
be slower until the system re-learns.

## Troubleshooting

### "Ollama not running"
```bash
ollama serve
# In another terminal:
ollama pull qwen2.5:32b-instruct-q4_K_M
ollama pull deepseek-r1:32b-qwen-distill-q4_K_M
```

### "Memory not yet initialized"
First run automatically initializes memory. If this error persists, check:
- `data/cache/` and `data/vectors/` are writable
- BGE-M3 model downloaded (happens automatically on first use)

### "Required columns missing"
Either rename your columns to `info` and `Resolution`, or update `config/settings.yaml`:
```yaml
data:
  input_fields:
    info_field: "YourColumnName"
    resolution_field: "YourResolutionColumn"
```

### Slow performance
- First-month run is slowest (no cache yet)
- Subsequent monthly runs hit cache 50%+ of cases
- Make sure GPU is being used (check `nvidia-smi` while running)
- Increase `llm.max_concurrent_requests` if GPU has headroom

### Out of memory (GPU)
Reduce concurrency in `config/settings.yaml`:
```yaml
llm:
  max_concurrent_requests: 2   # was 4
```

Or use smaller quantization:
```yaml
llm:
  primary_model:
    name: "qwen2.5:32b-instruct-q3_K_M"   # smaller
```

## Best Practices

1. **First run on small sample (1000 rows)** to validate the pipeline before
   running on full file.
2. **Review the `⚠` flagged rows** in the output — these are low-confidence
   cases that benefit from human review.
3. **Don't clear memory between monthly runs** — the system gets smarter over time.
4. **Tune `closure_rules` patterns** based on your data — adding common phrases
   from your CRM speeds up processing significantly.
5. **Backup `data/cache/` and `data/vectors/`** before major changes — these
   contain learned vocabulary and history.

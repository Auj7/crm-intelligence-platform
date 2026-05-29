#!/usr/bin/env bash
# ============================================================
# CRM Intelligence — Bootstrap (Linux / macOS)
# Usage: bash scripts/bootstrap.sh
# ============================================================

set -e

GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
step()    { echo -e "\n${BLUE}━━━ $1 ━━━${NC}"; }
ok()      { echo -e "${GREEN}✓ $1${NC}"; }
warn()    { echo -e "${YELLOW}⚠ $1${NC}"; }
err()     { echo -e "${RED}✗ $1${NC}"; }

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

cat <<'BANNER'

============================================================
       CRM Intelligence — Bootstrap Installer
============================================================
BANNER

# 1. Python
step "Step 1/7: Python version check"
if ! command -v python3 &>/dev/null; then
    err "Python 3 not found"; exit 1
fi
PYV=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [ "$(printf '%s\n' "3.11" "$PYV" | sort -V | head -n1)" != "3.11" ]; then
    err "Python 3.11+ required, found $PYV"; exit 1
fi
ok "Python $PYV"

# 2. Virtual env
step "Step 2/7: Virtual environment"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
ok "venv active: $(which python3)"

# 3. Upgrade pip
step "Step 3/7: Upgrading pip"
pip install --upgrade pip --quiet
ok "pip $(pip --version | cut -d' ' -f2)"

# 4. Install deps
step "Step 4/7: Installing Python packages (5-10 minutes)"
pip install -r requirements.txt --quiet
ok "All packages installed"

# 5. Ollama
step "Step 5/7: Checking Ollama"
if ! command -v ollama &>/dev/null; then
    warn "Ollama not found. Install from: https://ollama.com/download"
    SKIP_MODELS=1
else
    ok "Ollama detected: $(ollama --version 2>&1 | head -1)"
    pgrep -x ollama >/dev/null || { warn "Starting Ollama..."; ollama serve & sleep 3; }
fi

# 6. Download models
if [ -z "$SKIP_MODELS" ]; then
    step "Step 6/7: Downloading models (30-60 minutes, ~40GB)"
    echo "Pulling Qwen 2.5 32B..."
    ollama pull qwen2.5:32b-instruct-q4_K_M || warn "Qwen pull failed"
    echo "Pulling DeepSeek-R1 Distill 32B..."
    ollama pull deepseek-r1:32b-qwen-distill-q4_K_M || warn "DeepSeek pull failed"
    ok "Models downloaded"
else
    step "Step 6/7: Skipped (Ollama not installed)"
fi

# 7. Initialize
step "Step 7/7: Initialize taxonomy + verify"
TAX_FILE="data/taxonomy/CRM_Taxonomy_Dictionary.docx"
if [ ! -f "$TAX_FILE" ]; then
    warn "Place CRM_Taxonomy_Dictionary.docx in data/taxonomy/"
else
    python3 -m backend.data.taxonomy_loader && ok "Taxonomy parsed" || warn "Taxonomy failed"
fi
python3 -m backend.core.config && ok "Config OK" || warn "Config failed"

cat <<'DONE'

============================================================
            ✅  Bootstrap Complete!
============================================================
Next steps:
  1. source .venv/bin/activate
  2. Place CRM file in data/inputs/
  3. python -m tests.test_phase1 (verify Phase 1)
  4. Continue to Phase 2 setup

DONE

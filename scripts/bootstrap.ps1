# ============================================================
# CRM Intelligence — Bootstrap (Windows PowerShell)
# Usage: powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
# ============================================================

$ErrorActionPreference = "Stop"

function Step($m)    { Write-Host "`n--- $m ---" -ForegroundColor Cyan }
function Ok($m)      { Write-Host "[OK] $m" -ForegroundColor Green }
function Warn($m)    { Write-Host "[!] $m" -ForegroundColor Yellow }
function Err($m)     { Write-Host "[X] $m" -ForegroundColor Red }

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host @"

============================================================
       CRM Intelligence - Bootstrap Installer
============================================================
"@ -ForegroundColor Cyan

# 1. Python
Step "Step 1/7: Python check"
try {
    $pyv = (python --version 2>&1) -replace 'Python ', ''
    $maj, $min, $p = $pyv -split '\.'
    if ([int]$maj -lt 3 -or ([int]$maj -eq 3 -and [int]$min -lt 11)) {
        Err "Python 3.11+ required, found $pyv"; exit 1
    }
    Ok "Python $pyv"
} catch {
    Err "Python not found in PATH"; exit 1
}

# 2. venv
Step "Step 2/7: Virtual environment"
if (-not (Test-Path ".venv")) { python -m venv .venv }
& ".\.venv\Scripts\Activate.ps1"
Ok "venv active"

# 3. pip
Step "Step 3/7: Upgrading pip"
python -m pip install --upgrade pip --quiet
Ok "pip upgraded"

# 4. Deps
Step "Step 4/7: Installing packages (5-10 minutes)"
pip install -r requirements.txt --quiet
Ok "Packages installed"

# 5. Ollama
Step "Step 5/7: Ollama check"
$skipModels = $false
try {
    $ov = ollama --version 2>&1 | Select-Object -First 1
    Ok "Ollama: $ov"
} catch {
    Warn "Ollama not found. Install from: https://ollama.com/download"
    $skipModels = $true
}

# 6. Models
if (-not $skipModels) {
    Step "Step 6/7: Pulling models (30-60 min, ~40GB)"
    Write-Host "Qwen 2.5 32B..."
    try { ollama pull qwen2.5:32b-instruct-q4_K_M } catch { Warn "Qwen failed" }
    Write-Host "DeepSeek-R1 32B..."
    try { ollama pull deepseek-r1:32b-qwen-distill-q4_K_M } catch { Warn "DeepSeek failed" }
    Ok "Models pulled"
} else {
    Step "Step 6/7: Skipped (Ollama missing)"
}

# 7. Init
Step "Step 7/7: Initialize"
$taxFile = "data\taxonomy\CRM_Taxonomy_Dictionary.docx"
if (-not (Test-Path $taxFile)) {
    Warn "Place CRM_Taxonomy_Dictionary.docx in data\taxonomy\"
} else {
    try { python -m backend.data.taxonomy_loader; Ok "Taxonomy parsed" } catch { Warn "Taxonomy failed" }
}
try { python -m backend.core.config; Ok "Config OK" } catch { Warn "Config failed" }

Write-Host @"

============================================================
            SUCCESS! Bootstrap Complete!
============================================================
Next steps:
  1. .\.venv\Scripts\Activate.ps1
  2. Place CRM file in data\inputs\
  3. python -m tests.test_phase1
"@ -ForegroundColor Green

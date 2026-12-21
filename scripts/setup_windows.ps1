# VaultRAG one-command setup for Windows.
# Run this once, in PowerShell, from the folder that contains this script's parent.
# It needs Python 3.10 or newer installed from python.org with "Add Python to PATH" ticked.
# Nothing it does leaves your computer except downloading the public corpus, the
# embedding model, and the Python packages.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "1/5  Creating the Python environment..." -ForegroundColor Cyan
if (-not (Test-Path ".venv")) { python -m venv .venv }
. .\.venv\Scripts\Activate.ps1

Write-Host "2/5  Installing packages (a few minutes the first time)..." -ForegroundColor Cyan
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt

Write-Host "3/5  Downloading the public corpus..." -ForegroundColor Cyan
if (-not (Test-Path "data/raw/ori_pqal.json")) {
    New-Item -ItemType Directory -Force -Path data/raw | Out-Null
    Invoke-WebRequest -Uri "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json" -OutFile "data/raw/ori_pqal.json"
}
python scripts/fetch_pubmed_distractors.py --n 2500
python scripts/prepare_corpus.py --strategy recursive --size 60 --distractors data/raw/pubmed_distractors_1200.json

Write-Host "4/5  Building the ChromaDB vault (this is the slow part, about 3-6 minutes)..." -ForegroundColor Cyan
python scripts/build_index.py --batch 32 --max-seconds 100000

Write-Host "5/5  Packaging it for Yankee AI and proving nothing leaves the machine..." -ForegroundColor Cyan
python scripts/export_chroma.py
python scripts/run_audit.py

Write-Host ""
Write-Host "Done. The vault is built." -ForegroundColor Green
Write-Host "Next: right-click scripts\start_vault.ps1 and choose 'Run with PowerShell'."
Write-Host "Then in Yankee AI: Bookshelf icon -> Add Library -> Name: VaultRAG  Endpoint: http://127.0.0.1:8765/search"

# Start the VaultRAG search service that Yankee AI talks to. Leave this window open.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\.venv\Scripts\Activate.ps1
Write-Host "VaultRAG is starting. Leave this window open during the demo." -ForegroundColor Green
Write-Host "Endpoint for Yankee AI:  http://127.0.0.1:8765/search" -ForegroundColor Yellow
Start-Process "http://127.0.0.1:8765/health"
python vaultrag/server.py --db data/db/bge_small_recursive --port 8765

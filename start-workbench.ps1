<#
.SYNOPSIS
    Launch the FastAPI visualization/HITL backend and React + TypeScript Vite workbench.
#>

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Python virtual environment not found at $PythonExe. Run 'python -m venv .venv' and install backend/requirements.txt first."
}

function Stop-StalePortListener {
    param([int]$Port)
    $connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $connections) {
        if ($conn.OwningProcess -and $conn.OwningProcess -ne $PID) {
            Write-Host "Stopping previous listener on port $Port (PID $($conn.OwningProcess)) ..." -ForegroundColor Yellow
            Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}

Stop-StalePortListener -Port 8000
Stop-StalePortListener -Port 5173

Write-Host "[1/2] Starting FastAPI Backend (with --reload) on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath $PythonExe `
    -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload") `
    -WorkingDirectory $BackendDir

Write-Host "[2/2] Starting React + TypeScript Vite Workbench on http://localhost:5173 ..." -ForegroundColor Green
Set-Location $FrontendDir
npm run dev -- --strictPort

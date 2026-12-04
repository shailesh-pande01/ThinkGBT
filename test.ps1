param(
    [switch]$All
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "ERROR: Virtual environment not found. Run .\setup.ps1 first." -ForegroundColor Red
    exit 1
}

if ($All) {
    Write-Host "Running all pytest tests (including slow)..." -ForegroundColor Cyan
    & $venvPython -m pytest -q
} else {
    Write-Host "Running fast pytest suite (-m 'not slow')..." -ForegroundColor Cyan
    & $venvPython -m pytest -q -m "not slow"
}
exit $LASTEXITCODE

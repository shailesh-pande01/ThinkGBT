param(
    [ValidateSet("default", "tiny", "smoke")]
    [string]$Config = "default",
    [int]$Steps = 0,
    [int]$Threads = 0
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "ERROR: Virtual environment not found. Run .\setup.ps1 first." -ForegroundColor Red
    exit 1
}

$configPath = Join-Path $PSScriptRoot "configs\$Config.json"
$trainArgs = @("-m", "thinkgbt.training.train", "--config", $configPath)
if ($Steps -gt 0) {
    $trainArgs += @("--steps", "$Steps")
}
if ($Threads -gt 0) {
    $trainArgs += @("--threads", "$Threads")
}

Write-Host "=== ThinkGBT Training ($Config) ===" -ForegroundColor Cyan
& $venvPython @trainArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "=== Running Acceptance Evaluation ===" -ForegroundColor Cyan
$accArgs = @("-m", "thinkgbt.evaluation.acceptance")
if ($Threads -gt 0) {
    $accArgs += @("--threads", "$Threads")
}
& $venvPython @accArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$latestReport = Get-ChildItem -Path "reports" -Filter "acceptance_*.md" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($latestReport) {
    Write-Host "Acceptance report saved to: $($latestReport.FullName)" -ForegroundColor Green
}

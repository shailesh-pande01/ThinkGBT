$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pidFile = Join-Path $PSScriptRoot "reports\web.pid"
if (-not (Test-Path $pidFile)) {
    Write-Host "ThinkGBT web server is not running (no reports\web.pid found)." -ForegroundColor Yellow
    exit 0
}

$pidRaw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
if ($pidRaw) { $pidRaw = $pidRaw.Trim() }

if ($pidRaw -match "^\d+$") {
    $pidInt = [int]$pidRaw
    $proc = Get-Process -Id $pidInt -ErrorAction SilentlyContinue
    if ($proc) {
        Stop-Process -Id $pidInt -Force
        Write-Host "Stopped ThinkGBT web server (PID $pidInt)." -ForegroundColor Green
    } else {
        Write-Host "No running process found for PID $pidInt." -ForegroundColor Yellow
    }
} else {
    Write-Host "Invalid PID file contents; cleaning up." -ForegroundColor Yellow
}

Remove-Item $pidFile -Force -ErrorAction SilentlyContinue

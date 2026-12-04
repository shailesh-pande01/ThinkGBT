param(
    [int]$Port = 5000,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "ERROR: Virtual environment not found. Run .\setup.ps1 first." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "reports")) { New-Item -ItemType Directory -Path "reports" | Out-Null }
$pidFile = Join-Path $PSScriptRoot "reports\web.pid"
if (Test-Path $pidFile) {
    $existingPid = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
    if ($existingPid -match "^\d+$" -and (Get-Process -Id ([int]$existingPid) -ErrorAction SilentlyContinue)) {
        Write-Host "ThinkGBT web server is already running (PID $existingPid) at http://127.0.0.1:$Port" -ForegroundColor Yellow
        if (-not $NoBrowser) {
            Start-Process "http://127.0.0.1:$Port"
        }
        exit 0
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

$stdoutLog = Join-Path $PSScriptRoot "reports\web_stdout.log"
$stderrLog = Join-Path $PSScriptRoot "reports\web_stderr.log"

$proc = Start-Process -FilePath $venvPython `
    -ArgumentList "-m", "web.app", "--port", "$Port", "--pid-file", $pidFile `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

$url = "http://127.0.0.1:$Port/api/status"
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    if ($proc.HasExited) {
        Write-Host "ERROR: Web server exited prematurely (code $($proc.ExitCode)). Check $stderrLog" -ForegroundColor Red
        exit 1
    }
    try {
        $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 250
    }
}

if (-not $ready) {
    Write-Host "ERROR: Web server did not respond at $url within 10s. Check $stderrLog" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $pidFile)) {
    "$($proc.Id)" | Out-File -FilePath $pidFile -Encoding utf8
}

Write-Host "ThinkGBT web server running at http://127.0.0.1:$Port (PID $($proc.Id))" -ForegroundColor Green
Write-Host "Stop it anytime with: .\stop.ps1"
if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$Port"
}

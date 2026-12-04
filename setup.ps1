$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Find-SupportedPython {
    $candidates = @(
        @{ Cmd = "py"; Args = @("-3.12") },
        @{ Cmd = "py"; Args = @("-3.11") },
        @{ Cmd = "py"; Args = @("-3.13") },
        @{ Cmd = "py"; Args = @("-3.10") },
        @{ Cmd = "py"; Args = @("-3") },
        @{ Cmd = "python"; Args = @() }
    )
    foreach ($c in $candidates) {
        if (Get-Command $c.Cmd -ErrorAction SilentlyContinue) {
            try {
                $verStr = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" | & $c.Cmd @($c.Args) - 2>$null
                if ($LASTEXITCODE -eq 0 -and $verStr) {
                    $parts = $verStr.Trim().Split(".")
                    $maj = [int]$parts[0]
                    $min = [int]$parts[1]
                    if ($maj -eq 3 -and $min -ge 10 -and $min -le 13) {
                        return @{ Cmd = $c.Cmd; Args = $c.Args; Version = $verStr.Trim() }
                    }
                }
            } catch {
                # continue searching
            }
        }
    }
    return $null
}

Write-Host "=== ThinkGBT v0.1 Setup ===" -ForegroundColor Cyan

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $py = Find-SupportedPython
    if ($null -eq $py) {
        Write-Host "ERROR: Python 3.10-3.13 is required (3.11 or 3.12 recommended)." -ForegroundColor Red
        Write-Host "Please install Python 3.12 from https://www.python.org/downloads/ with 'Add Python to PATH' checked." -ForegroundColor Yellow
        exit 1
    }
    Write-Host "Using Python $($py.Version) ($($py.Cmd) $($py.Args -join ' '))"
    & $py.Cmd @($py.Args) -m venv .venv
} else {
    $existingVer = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" | & $venvPython -
    Write-Host "Using existing .venv (Python $existingVer)"
}

Write-Host "Upgrading pip..."
& $venvPython -m pip install --upgrade pip

Write-Host "Installing PyTorch (CPU-only wheel)..."
& $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu

Write-Host "Installing requirements.txt..."
& $venvPython -m pip install -r requirements.txt

if (-not (Test-Path "reports")) { New-Item -ItemType Directory -Path "reports" | Out-Null }
if (-not (Test-Path "checkpoints")) { New-Item -ItemType Directory -Path "checkpoints" | Out-Null }

Write-Host "Verifying PyTorch CPU installation..."
$envScript = @'
import platform, torch
print(f"python_version: {platform.python_version()}")
print(f"torch_version: {torch.__version__}")
print(f"cuda_available: {torch.cuda.is_available()}")
print(f"num_threads: {torch.get_num_threads()}")
a = torch.randn(16, 16)
b = torch.randn(16, 16)
c = a @ b
print(f"matmul_shape: {tuple(c.shape)}")
print(f"matmul_sum: {c.sum().item():.6f}")
'@
$envOut = $envScript | & $venvPython -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$envOut | Out-File -FilePath "reports\environment.txt" -Encoding utf8
$envOut | ForEach-Object { Write-Host "  $_" }

Write-Host "Preparing dataset..."
& $venvPython -m thinkgbt.data.prepare

Write-Host ""
Write-Host "Setup complete! Next steps:" -ForegroundColor Green
Write-Host "  .\test.ps1                 # run unit and integration tests"
Write-Host "  .\train.ps1 -Config smoke  # quick ~1 min pipeline check"
Write-Host "  .\train.ps1                # train the default 2-layer model"
Write-Host "  .\run.ps1                  # launch the local web chat"

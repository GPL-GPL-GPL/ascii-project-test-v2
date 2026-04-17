param(
    [string]$WorkspaceRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$PythonVersion = "3.10",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$workspace = Resolve-Path $WorkspaceRoot
$vendorDir = Join-Path $workspace "vendor"
$backendRoot = Join-Path $vendorDir "4D-Humans"
$venvDir = Join-Path $workspace ".venv-body"
$smplTarget = Join-Path $workspace "models\basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"
$hmr2Marker = Join-Path $venvDir "Lib\site-packages\hmr2\__init__.py"
$tmpRuntimeDir = Join-Path $workspace ".tmp-runtime"
$verificationScriptPath = Join-Path $tmpRuntimeDir "body-model-verify.py"
$statusPath = Join-Path $tmpRuntimeDir "body-model-runtime-status.json"

function Write-Step {
    param([string]$Message)
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Require-Command {
    param([string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command '$Name' was not found on PATH."
    }
}

function Ensure-Directory {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Invoke-Step {
    param(
        [string]$Label,
        [scriptblock]$Action
    )
    Write-Step $Label
    & $Action
}

function Assert-LastExitCode {
    param([string]$Context)
    if ($LASTEXITCODE -ne 0) {
        throw "$Context failed with exit code $LASTEXITCODE."
    }
}

function Write-InstallStatus {
    param(
        [string]$Path,
        [hashtable]$Payload
    )
    $Payload | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Path -Encoding UTF8
}

Write-Host "Workspace: $workspace"

Require-Command "uv"
Require-Command "git"
Ensure-Directory $vendorDir
Ensure-Directory $tmpRuntimeDir

$installError = $null
$verificationJson = "{}"
$verificationPassed = $false
$verification = $null
$imports = @{}

Invoke-Step "Ensuring uv-managed Python $PythonVersion is installed" {
    uv python install $PythonVersion
    Assert-LastExitCode "uv python install"
}

$pythonPath = (& uv python find $PythonVersion).Trim()
Assert-LastExitCode "uv python find"
if (-not $pythonPath) {
    throw "uv did not return a Python path for version $PythonVersion."
}

if ($Force -and (Test-Path -LiteralPath $venvDir)) {
    Invoke-Step "Removing existing body-model virtualenv" {
        Remove-Item -LiteralPath $venvDir -Recurse -Force
    }
}

if (-not (Test-Path -LiteralPath $venvDir)) {
    Invoke-Step "Creating body-model virtualenv with uv-managed Python $PythonVersion" {
        uv venv --python $pythonPath $venvDir
        Assert-LastExitCode "uv venv"
    }
} else {
    Write-Step "Using existing body-model virtualenv at $venvDir"
}

$pythonExe = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Expected virtualenv python at $pythonExe"
}

if (-not (Test-Path -LiteralPath $backendRoot)) {
    Invoke-Step "Cloning 4D-Humans" {
        git clone https://github.com/shubham-goel/4D-Humans.git $backendRoot
        Assert-LastExitCode "git clone"
    }
} else {
    Invoke-Step "Updating existing 4D-Humans checkout" {
        git -C $backendRoot fetch --all --tags --prune
        Assert-LastExitCode "git fetch"
        git -C $backendRoot pull --ff-only
        Assert-LastExitCode "git pull"
    }
}

try {
    Invoke-Step "Upgrading pip in body-model virtualenv" {
        & $pythonExe -m ensurepip --upgrade
        Assert-LastExitCode "python -m ensurepip"
        & $pythonExe -m pip install --upgrade pip wheel "setuptools<82"
        Assert-LastExitCode "python -m pip install --upgrade pip wheel setuptools<82"
    }

    Push-Location $backendRoot
    try {
        Invoke-Step "Installing editable 4D-Humans base package" {
            & $pythonExe -m pip install --no-build-isolation -e "."
            Assert-LastExitCode "4D-Humans editable install"
        }
        Invoke-Step "Installing Windows body-model runtime packages" {
            & $pythonExe -m pip install smplx joblib numpy torch torchvision torchaudio opencv-python omegaconf hydra-core
            Assert-LastExitCode "supporting runtime package install"
        }
    }
    finally {
        Pop-Location
    }
}
catch {
    $installError = $_.Exception.Message
}

$verificationScript = @'
import importlib
import json
import sys

modules = {
    "torch": "torch",
    "torchvision": "torchvision",
    "cv2": "cv2",
    "smplx": "smplx",
    "joblib": "joblib",
    "numpy": "numpy",
    "omegaconf": "omegaconf",
    "hydra": "hydra",
    "hmr2": "hmr2",
}

results = {}
for key, module_name in modules.items():
    try:
        importlib.import_module(module_name)
        results[key] = "ok"
    except Exception as exc:
        results[key] = f"ERROR: {exc}"

print(json.dumps(results))
failed = {key: value for key, value in results.items() if value != "ok"}
sys.exit(1 if failed else 0)
'@

Set-Content -LiteralPath $verificationScriptPath -Value $verificationScript -Encoding UTF8

Write-Step "Verifying installed imports"
$verificationJson = & $pythonExe $verificationScriptPath
$verificationPassed = $LASTEXITCODE -eq 0

if (-not $verificationJson) {
    $verificationJson = "{}"
}

try {
    $verification = $verificationJson | ConvertFrom-Json
}
catch {
    $verification = $null
}

if ($verification -ne $null) {
    $verification.PSObject.Properties | ForEach-Object {
        $imports[$_.Name] = $_.Value
    }
}

$runtimeReady = (Test-Path -LiteralPath $backendRoot) -and (Test-Path -LiteralPath $pythonExe) -and $verificationPassed
$smplReady = Test-Path -LiteralPath $smplTarget
$missingItems = @()
if (-not $runtimeReady) {
    $missingItems += "validated Python/body-model backend install"
}
if (-not $smplReady) {
    $missingItems += "SMPL neutral model"
}

$statusPayload = [ordered]@{
    generated_at = (Get-Date).ToUniversalTime().ToString("o")
    backend = "hmr2_windows"
    python_path = if (Test-Path -LiteralPath $pythonExe) { $pythonExe } else { $null }
    backend_root = if (Test-Path -LiteralPath $backendRoot) { $backendRoot } else { $null }
    smpl_model_path = if ($smplReady) { $smplTarget } else { $null }
    runtime_ready = $runtimeReady
    smpl_ready = $smplReady
    overall_ready = ($runtimeReady -and $smplReady)
    install_error = $installError
    missing_items = $missingItems
    imports = $imports
}
Write-InstallStatus -Path $statusPath -Payload $statusPayload

Write-Host ""
Write-Host "Body model runtime summary" -ForegroundColor Green
Write-Host "Python:     $pythonExe"
Write-Host "Backend:    $backendRoot"
Write-Host "HMR2:       $hmr2Marker"
Write-Host "SMPL model: $smplTarget"
Write-Host "Status:     $statusPath"
Write-Host ""
Write-Host "Verification:"
if ($verification -ne $null) {
    $verification.PSObject.Properties | ForEach-Object {
        Write-Host ("  {0}: {1}" -f $_.Name, $_.Value)
    }
} else {
    Write-Host "  Unable to parse verification output:"
    Write-Host "  $verificationJson"
}

Write-Host ""
if (-not $runtimeReady) {
    if ($installError) {
        Write-Host "Install error: $installError" -ForegroundColor Red
    }
    Write-Host "NOT READY: Python/backend installation is incomplete. Review the verification results above." -ForegroundColor Red
    exit 1
}

if (-not $smplReady) {
    Write-Host "PARTIALLY READY: Python/body-model runtime is installed, but the SMPL neutral model is still missing." -ForegroundColor Yellow
    Write-Host "Place it here:" -ForegroundColor Yellow
    Write-Host "  $smplTarget" -ForegroundColor Yellow
    exit 2
}

Write-Host "READY: Python runtime, backend, and SMPL model are all present." -ForegroundColor Green

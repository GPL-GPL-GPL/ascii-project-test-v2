param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Ensure-Directory {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Download-File {
    param(
        [string]$Uri,
        [string]$Destination
    )
    Write-Step "Downloading $Uri"
    Invoke-WebRequest -Uri $Uri -OutFile $Destination
}

function Clear-DirectoryContents {
    param([string]$Path)
    if (Test-Path -LiteralPath $Path) {
        Get-ChildItem -LiteralPath $Path -Force | Remove-Item -Recurse -Force
    }
}

$workspaceRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$vendorRoot = Join-Path $workspaceRoot "vendor"
$ffmpegRoot = Join-Path $vendorRoot "ffmpeg"
$ffmpegBin = Join-Path $ffmpegRoot "bin"
$onnxRoot = Join-Path $vendorRoot "onnxruntime"
$modelsRoot = Join-Path $workspaceRoot "models"
$tempRoot = Join-Path $workspaceRoot ".tmp-runtime"

Ensure-Directory $vendorRoot
Ensure-Directory $ffmpegRoot
Ensure-Directory $onnxRoot
Ensure-Directory $modelsRoot
Ensure-Directory $tempRoot

$ffmpegUrl = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
$onnxVersion = "1.24.2"
$onnxUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/$onnxVersion/microsoft.ml.onnxruntime.directml.$onnxVersion.nupkg"
$modelUrl = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"

$ffmpegZip = Join-Path $tempRoot "ffmpeg.zip"
$onnxPackage = Join-Path $tempRoot "onnxruntime-directml.nupkg"
$onnxZip = Join-Path $tempRoot "onnxruntime-directml.zip"
$ffmpegExtract = Join-Path $tempRoot "ffmpeg"
$onnxExtract = Join-Path $tempRoot "onnxruntime"
$modelPath = Join-Path $modelsRoot "depth-small.onnx"

if ($Force -or -not ((Test-Path (Join-Path $ffmpegBin "ffmpeg.exe")) -and (Test-Path (Join-Path $ffmpegBin "ffprobe.exe")))) {
    Download-File -Uri $ffmpegUrl -Destination $ffmpegZip
    if (Test-Path -LiteralPath $ffmpegExtract) {
        Remove-Item -LiteralPath $ffmpegExtract -Recurse -Force
    }
    Expand-Archive -Path $ffmpegZip -DestinationPath $ffmpegExtract -Force
    $ffmpegSource = Get-ChildItem -Path $ffmpegExtract -Directory | Select-Object -First 1
    if (-not $ffmpegSource) {
        throw "Failed to find extracted FFmpeg directory."
    }
    Ensure-Directory $ffmpegBin
    Clear-DirectoryContents $ffmpegBin
    Copy-Item -Path (Join-Path $ffmpegSource.FullName "bin\\*") -Destination $ffmpegBin -Recurse -Force
}

if ($Force -or -not ((Test-Path (Join-Path $onnxRoot "onnxruntime.dll")) -and (Test-Path (Join-Path $onnxRoot "onnxruntime_providers_shared.dll")))) {
    Download-File -Uri $onnxUrl -Destination $onnxPackage
    if (Test-Path -LiteralPath $onnxExtract) {
        Remove-Item -LiteralPath $onnxExtract -Recurse -Force
    }
    Copy-Item -LiteralPath $onnxPackage -Destination $onnxZip -Force
    Expand-Archive -Path $onnxZip -DestinationPath $onnxExtract -Force
    Ensure-Directory $onnxRoot
    $nativeDir = Join-Path $onnxExtract "runtimes\\win-x64\\native"
    if (-not (Test-Path -LiteralPath $nativeDir)) {
        throw "Failed to find ONNX Runtime native DLL directory."
    }
    Clear-DirectoryContents $onnxRoot
    Copy-Item -Path (Join-Path $nativeDir "*.dll") -Destination $onnxRoot -Force
}

if ($Force -or -not (Test-Path -LiteralPath $modelPath)) {
    Download-File -Uri $modelUrl -Destination $modelPath
}

Write-Step "Runtime ready"
Write-Host "FFmpeg:   $(Join-Path $ffmpegBin 'ffmpeg.exe')"
Write-Host "FFprobe:  $(Join-Path $ffmpegBin 'ffprobe.exe')"
Write-Host "ORT DLL:  $(Join-Path $onnxRoot 'onnxruntime.dll')"
Write-Host "Model:    $modelPath"

<#
.SYNOPSIS
Recreates the local VIGIL-ROVER X Python environments on another machine.

.DESCRIPTION
Rebuilds `.tools/rover-env` (simulation runtime) and `.venv` (Kaggle CLI &
notebook helpers) from the pinned lockfiles in the repository root.

On Linux/macOS, recreate the same environments with:
  micromamba env create -f environment-rover-env.yml -p .tools/rover-env
  uv venv .venv --python 3.11 && uv pip install --python .venv -r requirements-venv.txt
#>
param(
    [switch]$SkipRoverEnv,
    [switch]$SkipVenv,
    [switch]$SkipLfs
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:XDG_CACHE_HOME = Join-Path $PSScriptRoot '.cache'
    $env:PIP_CACHE_DIR = Join-Path $env:XDG_CACHE_HOME 'pip'
    $env:TEMP = Join-Path $env:XDG_CACHE_HOME 'tmp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Force $env:TEMP | Out-Null

    if (-not $SkipLfs) {
        $lfs = Get-Command git-lfs -ErrorAction SilentlyContinue
        if ($lfs) {
            Write-Host 'Pulling Git LFS data files...' -ForegroundColor Cyan
            git lfs pull
        } else {
            Write-Warning 'git-lfs not found; large connectome files in data/fafb-v783/ may be LFS pointers.'
        }
    }

    if (-not $SkipRoverEnv) {
        $roverTarget = Join-Path $PSScriptRoot '.tools/rover-env'
        $mamba = Get-Command micromamba -ErrorAction SilentlyContinue
        $conda = Get-Command conda -ErrorAction SilentlyContinue
        $uv    = Get-Command uv -ErrorAction SilentlyContinue

        if ($mamba) {
            Write-Host 'Creating .tools/rover-env with micromamba...' -ForegroundColor Cyan
            & $mamba.Source create -y -p $roverTarget -f (Join-Path $PSScriptRoot 'environment-rover-env.yml')
        } elseif ($conda) {
            Write-Host 'Creating .tools/rover-env with conda...' -ForegroundColor Cyan
            & $conda.Source env create -y -p $roverTarget -f (Join-Path $PSScriptRoot 'environment-rover-env.yml')
        } elseif ($uv) {
            Write-Host 'Creating .tools/rover-env with uv...' -ForegroundColor Cyan
            & $uv.Source venv $roverTarget --python 3.11
            & $uv.Source pip install --python (Join-Path $roverTarget 'Scripts/python.exe') -r (Join-Path $PSScriptRoot 'requirements-rover-env.txt')
        } else {
            Write-Host 'Creating .tools/rover-env with python -m venv + pip...' -ForegroundColor Cyan
            python -m venv $roverTarget
            & (Join-Path $roverTarget 'Scripts/python.exe') -m pip install -r (Join-Path $PSScriptRoot 'requirements-rover-env.txt')
        }
        if ($LASTEXITCODE -ne 0) { throw "Failed creating $roverTarget" }
    }

    if (-not $SkipVenv) {
        $venvTarget = Join-Path $PSScriptRoot '.venv'
        $uv = Get-Command uv -ErrorAction SilentlyContinue
        if ($uv) {
            Write-Host 'Creating .venv with uv...' -ForegroundColor Cyan
            & $uv.Source venv $venvTarget --python 3.11
            & $uv.Source pip install --python (Join-Path $venvTarget 'Scripts/python.exe') -r (Join-Path $PSScriptRoot 'requirements-venv.txt')
        } else {
            Write-Host 'Creating .venv with python -m venv + pip...' -ForegroundColor Cyan
            python -m venv $venvTarget
            & (Join-Path $venvTarget 'Scripts/python.exe') -m pip install -r (Join-Path $PSScriptRoot 'requirements-venv.txt')
        }
        if ($LASTEXITCODE -ne 0) { throw "Failed creating $venvTarget" }
    }

    Write-Host 'Environment setup complete. Run: .\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_*.py"' -ForegroundColor Green
} finally {
    Pop-Location
}

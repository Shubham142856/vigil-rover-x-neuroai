<#
.SYNOPSIS
  Single-command Windows launcher for VIGIL X AURORA 4K Studio Web.
  Starts the Vite/preview server cleanly and opens the 4K studio in your default browser.
#>
param(
  [switch]$BuildFirst = $false,
  [switch]$Dev = $true,
  [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$StudioDir = Join-Path $RepoRoot "studio_web"

if (-not (Test-Path (Join-Path $StudioDir "node_modules"))) {
  Write-Host "[AURORA] Installing frontend dependencies..." -ForegroundColor Cyan
  Push-Location $StudioDir
  npm install
  Pop-Location
}

Push-Location $StudioDir
try {
  if ($BuildFirst -or -not $Dev) {
    Write-Host "[AURORA] Building production bundle..." -ForegroundColor Cyan
    npm run build
  }
  $url = "http://127.0.0.1:$Port/"
  Write-Host "[AURORA] Launching VIGIL X 4K Studio at $url (PyBullet native fallback: .\rover-python.ps1 VIGIL_NEURO_FINAL\launch_real_world_sim.py)" -ForegroundColor Green
  Start-Process $url
  if ($Dev) {
    npx vite --host 127.0.0.1 --port $Port
  } else {
    npx vite preview --host 127.0.0.1 --port $Port
  }
} finally {
  Pop-Location
}

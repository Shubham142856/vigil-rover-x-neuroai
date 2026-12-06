$runtime = Join-Path $PSScriptRoot '.venv-malecns'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:TEMP = Join-Path $PSScriptRoot '.cache/tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $PSScriptRoot '.cache'
$env:PIP_CACHE_DIR = Join-Path $env:XDG_CACHE_HOME 'pip'
$env:CUPY_CACHE_DIR = Join-Path $env:XDG_CACHE_HOME 'cupy'
New-Item -ItemType Directory -Force $env:TEMP, $env:CUPY_CACHE_DIR | Out-Null
$current = (Get-Location).Path
$outside = $current -ne $PSScriptRoot -and -not $current.StartsWith(
    "$PSScriptRoot\", [StringComparison]::OrdinalIgnoreCase)
if ($outside) { Push-Location -LiteralPath $PSScriptRoot }
try {
    & "$runtime\Scripts\python.exe" -B @args
    $result = $LASTEXITCODE
} finally {
    if ($outside) { Pop-Location }
}
exit $result

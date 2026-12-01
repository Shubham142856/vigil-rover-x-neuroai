$runtime = Join-Path $PSScriptRoot '.tools/rover-env'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PATH = "$runtime\Library\bin;$runtime;" + $env:PATH
$env:TEMP = Join-Path $PSScriptRoot '.cache/tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $PSScriptRoot '.cache'
$env:PIP_CACHE_DIR = Join-Path $env:XDG_CACHE_HOME 'pip'
$env:KAGGLEHUB_CACHE = Join-Path $env:XDG_CACHE_HOME 'kagglehub'
$env:TORCH_HOME = Join-Path $env:XDG_CACHE_HOME 'torch'
$env:HF_HOME = Join-Path $env:XDG_CACHE_HOME 'huggingface'
$env:MPLCONFIGDIR = Join-Path $env:XDG_CACHE_HOME 'matplotlib'
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
# Relative run outputs belong to the project even when launched from elsewhere.
$current = (Get-Location).Path
$outside = $current -ne $PSScriptRoot -and -not $current.StartsWith(
    "$PSScriptRoot\", [StringComparison]::OrdinalIgnoreCase)
if ($outside) { Push-Location -LiteralPath $PSScriptRoot }
try {
    & "$runtime/python.exe" -B @args
    $result = $LASTEXITCODE
} finally {
    if ($outside) { Pop-Location }
}
exit $result

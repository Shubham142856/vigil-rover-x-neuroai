# Launch the project in a separate IDE profile on the project drive.
$ErrorActionPreference = 'Stop'
$cli = Get-Command antigravity-ide.cmd -ErrorAction SilentlyContinue
$live = Get-Process -Name 'Antigravity IDE' -ErrorAction SilentlyContinue |
    Where-Object Path | Select-Object -First 1
$candidates = @(
    if ($live) { Join-Path (Split-Path $live.Path) 'bin/antigravity-ide.cmd' }
    if ($cli) { $cli.Source }
    'E:\appdata\Programs\Antigravity IDE\bin\antigravity-ide.cmd'
)
$launcher = $candidates | Where-Object {
    (Test-Path -LiteralPath $_) -and
    (Test-Path -LiteralPath (Join-Path (Split-Path $_) '../resources/app/out/cli.js'))
} | Select-Object -First 1
if (-not $launcher) { throw 'A complete Antigravity IDE installation was not found.' }
$private = Join-Path $PSScriptRoot '.tools/antigravity'
$processHome = Join-Path $private 'home'
$settings = @{
    USERPROFILE = $processHome
    HOME = $processHome
    APPDATA = Join-Path $processHome 'AppData/Roaming'
    LOCALAPPDATA = Join-Path $processHome 'AppData/Local'
    TEMP = Join-Path $PSScriptRoot '.cache/tmp'
    TMP = Join-Path $PSScriptRoot '.cache/tmp'
    XDG_CACHE_HOME = Join-Path $PSScriptRoot '.cache'
    KAGGLEHUB_CACHE = Join-Path $PSScriptRoot '.cache/kagglehub'
}
$saved = @{}
try {
    foreach ($name in $settings.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        New-Item -ItemType Directory -Force $settings[$name] | Out-Null
        [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
    }
    $profileDir = Join-Path $private 'user-data'
    $extensionsDir = Join-Path $private 'extensions'
    New-Item -ItemType Directory -Force -Path $profileDir, $extensionsDir | Out-Null
    & $launcher --user-data-dir $profileDir --extensions-dir $extensionsDir $PSScriptRoot @args
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}

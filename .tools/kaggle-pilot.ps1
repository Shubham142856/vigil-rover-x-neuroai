$env:TEMP='D:/rover/.cache/tmp'
$env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:KAGGLE_CONFIG_DIR='D:/rover/.tools/profile/.kaggle'
$env:KAGGLEHUB_CACHE='D:/rover/.cache/kagglehub'
$env:XDG_CACHE_HOME='D:/rover/.cache'
$env:HOME='D:/rover/.tools/profile'
$env:APPDATA='D:/rover/.tools/profile/Roaming'
$env:LOCALAPPDATA='D:/rover/.tools/profile/Local'
if (-not $env:KAGGLE_API_TOKEN -and (Test-Path 'C:/Users/HP/.kaggle/access_token')) {
    $env:KAGGLE_API_TOKEN=[IO.File]::ReadAllText('C:/Users/HP/.kaggle/access_token').Trim()
}
& 'D:/rover/.venv/Scripts/kaggle.exe' @args
exit $LASTEXITCODE

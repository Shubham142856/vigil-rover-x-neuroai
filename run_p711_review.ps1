# Run from a terminal on the laptop. Reuse completed reports and active timing work.
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot 'rover-python.ps1'
    $runs = Join-Path $PSScriptRoot 'runs/p711-safety'
    & $python -m unittest discover -s VIGIL_NEURO_FINAL -p 'test_p711*.py' -q
    if ($LASTEXITCODE) { throw 'P7.11 regression failed' }
    $jobs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.ExecutablePath -eq (Join-Path $PSScriptRoot '.tools\rover-env\python.exe') -and
        $_.CommandLine -match 'p711_crossing_eval\.py.*deadlines.*confirmed'
    }
    foreach ($job in $jobs) {
        Write-Host "Waiting for existing timing job $($job.ProcessId)"
        Wait-Process -Id $job.ProcessId -ErrorAction SilentlyContinue
    }
    $report = Join-Path $runs 'MotionConfirmedPlanner-deadlines.json'
    $expected = @(74007,75000,78008,78009) + @(77000..77015)
    function Complete-TimingReport {
        if (!(Test-Path -LiteralPath $report)) { return $false }
        $rows = Get-Content -Raw -LiteralPath $report | ConvertFrom-Json
        return ($rows.Count -eq 20 -and !(Compare-Object $expected @($rows.seed)))
    }
    if (!(Complete-TimingReport)) {
        & $python VIGIL_NEURO_FINAL/p711_crossing_eval.py deadlines --mode confirmed --workers 1
        if ($LASTEXITCODE -or !(Complete-TimingReport)) { throw 'Incomplete timing panel' }
    }
    $rows = Get-Content -Raw -LiteralPath $report | ConvertFrom-Json
    $rows | Format-Table seed, body_collisions, collision_free_goal_completion, ctrl_p95_ms, missed_50ms_deadlines
    Write-Host "Worst episode p95 (ms): $(($rows | Measure-Object ctrl_p95_ms -Maximum).Maximum)"
    Write-Host "Missed 50 ms deadlines: $(($rows | Measure-Object missed_50ms_deadlines -Sum).Sum)"
    Write-Host "Evidence: $runs"
} finally {
    Pop-Location
}

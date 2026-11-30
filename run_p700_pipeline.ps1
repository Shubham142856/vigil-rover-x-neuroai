# P7.0 pipeline: closed-loop labels -> Kaggle GPU fine-tune -> paired CPU evaluation.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File D:\rover\run_p700_pipeline.ps1
# Re-running resumes: finished steps are skipped. Everything stays on D:.
param([int]$Workers = 4, [int]$PollSeconds = 60)

$ErrorActionPreference = 'Continue'   # native exit codes are checked explicitly by Check
Set-Location $PSScriptRoot
$env:TEMP = Join-Path $PSScriptRoot '.cache/tmp'; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP, 'runs/p700-threat-loop' | Out-Null
Start-Transcript -Append -Path 'runs/p700-threat-loop/pipeline.log' | Out-Null

$Kaggle  = Join-Path $PSScriptRoot '.venv/Scripts/kaggle.exe'
$Py      = Join-Path $PSScriptRoot 'rover-python.ps1'
$Dataset = 'shubhamraikwar142/vigil-rover-x-p700-utility-input'
$Kernel  = 'shubhamraikwar142/vigil-rover-x-p700-closed-loop-utility'
$Labels  = 'runs/p700-threat-loop/labels/manifest.json'
$GpuDir  = 'runs/p700-threat-loop/gpu'
$Weights = "$GpuDir/p700_weights.npz"

function Step($name) { Write-Host "`n==== $(Get-Date -Format HH:mm:ss)  $name ====" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

# 1. Closed-loop labels (about 80 min on 4 cores)
$full = (Test-Path $Labels) -and ((Get-Content $Labels -Raw | ConvertFrom-Json).splits.train.worlds.Count -eq 48)
if ($full) { Step '1/6 labels already collected - skipping' } else {
    Step '1/6 collecting closed-loop labels (48 train + 12 val worlds)'
    & $Py VIGIL_NEURO_FINAL/p700_closed_loop_labels.py --workers $Workers; Check 'label collection'
}

# 2-4. Stage, upload dataset, push GPU kernel
if (Test-Path $Weights) { Step '2-5/6 GPU weights already downloaded - skipping Kaggle' } else {
    Step '2/6 staging upload folder'
    & $Py VIGIL_NEURO_FINAL/p700_kaggle_stage.py; Check 'staging'

    Step '3/6 uploading Kaggle dataset'
    # Kaggle answers 403 with exit code 0 for a missing dataset, so test the text, not the exit code.
    $exists = ((& $Kaggle datasets status $Dataset 2>&1) -join ' ') -match '(?i)ready|pending|running'
    if ($exists) { & $Kaggle datasets version -p runs/p700-threat-loop/upload -m "closed-loop labels $(Get-Date -Format s)" }
    else { & $Kaggle datasets create -p runs/p700-threat-loop/upload }
    Check 'dataset upload'
    do { Start-Sleep 15; $s = (& $Kaggle datasets status $Dataset 2>&1) -join ' '; Write-Host "  dataset: $s" } until ($s -match 'ready')

    Step '4/6 pushing GPU kernel'
    & $Kaggle kernels push -p VIGIL_NEURO_FINAL/kaggle-p700-utility; Check 'kernel push'

    # 5. Wait for the T4 run, then download outputs
    Step '5/6 waiting for Kaggle GPU run (check kaggle.com > Your Work > Code)'
    do {
        Start-Sleep $PollSeconds
        $s = (& $Kaggle kernels status $Kernel 2>&1) -join ' '
        Write-Host "  $(Get-Date -Format HH:mm:ss) $s"
    } until ($s -match '(?i)complete|error|cancel')
    New-Item -ItemType Directory -Force $GpuDir | Out-Null
    & $Kaggle kernels output $Kernel -p $GpuDir; Check 'kernel output download'
    if ($s -notmatch '(?i)complete' -or -not (Test-Path $Weights)) { throw "Kaggle run did not produce weights: $s (see $GpuDir)" }
}

# 6. Paired CPU evaluation (reference vs retrained, same controller, threat-loop limit 6)
Step '6/6 evaluating: dev panel + held-out chicane layouts'
& $Py VIGIL_NEURO_FINAL/p700_threat_loop_trial.py dev --limit 6 --workers $Workers --weights $Weights --tag gpu; Check 'dev eval'
& $Py VIGIL_NEURO_FINAL/p700_threat_loop_trial.py holdout --limit 6 --workers $Workers --tag ref; Check 'holdout eval (reference)'
& $Py VIGIL_NEURO_FINAL/p700_threat_loop_trial.py holdout --limit 6 --workers $Workers --weights $Weights --tag gpu; Check 'holdout eval (retrained)'

Step 'DONE - tell Claude to fetch the results'
Stop-Transcript | Out-Null

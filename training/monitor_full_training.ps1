param(
    [Parameter(Mandatory = $true)]
    [int]$TrainingProcessId
)

# This watcher does not signal, alter, or restart the training process.  It
# evaluates only after the existing launcher has exited and verified weights
# have been published by training/train.py.
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Best = Join-Path $ProjectRoot 'models\best.pt'
$Last = Join-Path $ProjectRoot 'models\last.pt'

Write-Output "Waiting for existing training launcher PID $TrainingProcessId."
Wait-Process -Id $TrainingProcessId

if (-not (Test-Path -LiteralPath $Best) -or -not (Test-Path -LiteralPath $Last)) {
    throw 'Training ended without both published models/best.pt and models/last.pt; evaluation was not run.'
}

& $Python -c "from ultralytics import YOLO; m=YOLO(r'$Best'); expected={0:'Drowning',1:'Person out of water',2:'Swimming'}; actual={int(k):str(v) for k,v in m.names.items()}; print(actual); assert actual == expected, f'Unexpected class mapping: {actual}'"
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint class verification failed; evaluation was not run.' }

Write-Output 'Verified best.pt, last.pt, and the exact three-class mapping. Starting held-out test evaluation.'
Push-Location $ProjectRoot
try {
    & $Python training\evaluate.py --weights models\best.pt
    if ($LASTEXITCODE -ne 0) { throw "Held-out evaluation failed with exit code $LASTEXITCODE." }
    Write-Output 'Held-out evaluation completed. The Model Performance dashboard will discover evaluation_report.json automatically.'
}
finally {
    Pop-Location
}

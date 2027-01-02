$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$PY = 'F:\env\python311\python.exe'
$LOG = Join-Path $BASE 'logs\tiers_verify.log'

function W($m) {
    $l = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $m
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

W ('=== tiers verify watcher start pid=' + $PID + ' ===')
$done = Join-Path $BASE 'out_mingyan_v14\_tiers_done.txt'
$t0 = Get-Date
while (-not (Test-Path $done)) {
    Start-Sleep -Seconds 60
    if (((Get-Date) - $t0).TotalHours -gt 26) { W 'wait timeout, exit'; exit 1 }
}
W 'tiers training done, start inference verify'

$env:HF_HOME = 'F:\env\hf'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '1'
$env:TMP = 'F:\env\tmp'
$env:TEMP = 'F:\env\tmp'

foreach ($t in @('v4pro', 'v4flash', 'v4air')) {
    $out = Join-Path $BASE ('out_' + $t)
    $ad = Join-Path $out 'final'
    $sf = Join-Path $ad 'adapter_model.safetensors'
    if (-not (Test-Path $sf)) { W ('skip ' + $t + ' (no final)'); continue }
    $env:ADAPT = $ad
    $env:OUTDIR = $out
    W ('verify ' + $t + ' start')
    & $PY (Join-Path $BASE 'tools\infer_v12.py') *>> (Join-Path $BASE ('logs\infer_' + $t + '.out'))
    W ('verify ' + $t + ' exit=' + $LASTEXITCODE)
}
W '=== tiers verify done ==='
('verify done ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Set-Content -Path (Join-Path $BASE 'logs\_tiers_verify_done.txt') -Encoding UTF8
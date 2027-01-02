$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$LOG = Join-Path $BASE 'logs\tiers_promote.log'

function W($m) {
    $l = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $m
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

W ('=== tiers promote watcher start pid=' + $PID + ' ===')

$done = Join-Path $BASE 'logs\_tiers_verify_done.txt'
$t0 = Get-Date
while (-not (Test-Path $done)) {
    Start-Sleep -Seconds 60
    if (((Get-Date) - $t0).TotalHours -gt 44) { W 'wait timeout, exit'; exit 1 }
}
W 'verify done, promoting trained tiers into models'

foreach ($t in @('v4pro', 'v4flash', 'v4air')) {
    $src = Join-Path $BASE ('out_' + $t + '\final')
    $dst = Join-Path $BASE ('models\MingYan-4B-' + $t + '-t')
    $sf = Join-Path $src 'adapter_model.safetensors'
    if (-not (Test-Path $sf)) { W ('skip ' + $t + ' (no final)'); continue }
    robocopy $src $dst /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
    $rc = $LASTEXITCODE
    if ($rc -lt 8) { W ('promoted ' + $t + ' -> ' + $dst + ' rc=' + $rc) }
    else { W ('promote FAILED ' + $t + ' rc=' + $rc) }
}
W '=== promote done ==='
('promote done ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Set-Content -Path (Join-Path $BASE 'logs\_tiers_promote_done.txt') -Encoding UTF8
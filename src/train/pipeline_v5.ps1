$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$LOG = Join-Path $BASE 'logs\pipeline_v5.log'

function W($m) {
    $l = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $m
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

function CheckFinal($tier) {
    $f = Join-Path $BASE ('out_' + $tier + '\final\adapter_model.safetensors')
    if (Test-Path $f) {
        $mb = [math]::Round((Get-Item $f).Length / 1MB, 1)
        W ('final OK ' + $tier + ' ' + $mb + ' MB')
    } else {
        W ('final MISSING ' + $tier)
    }
}

W ('=== V5 tiers pipeline start pid=' + $PID + ' mode=DUAL-GPU serial data=v5mix ===')

$w = Join-Path $BASE 'tiers_worker_v5.ps1'

$tiers = @('v4pro', 'v4flash', 'v4air')
$rs    = @('64', '32', '16')
$ports = @('29631', '29632', '29633')

for ($i = 0; $i -lt $tiers.Count; $i++) {
    $tier = $tiers[$i]
    $rr = $rs[$i]
    $port = $ports[$i]

    $initT = Join-Path $BASE ('models\MingYan-4B-' + $tier + '-t')
    $init = $initT
    if (-not (Test-Path (Join-Path $initT 'adapter_model.safetensors'))) {
        $init = Join-Path $BASE ('models\MingYan-4B-' + $tier)
    }

    W ('start ' + $tier + ' cuda=0,1 r=' + $rr + ' port=' + $port + ' nproc=2 init=' + $init)
    $t0 = Get-Date
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $w -Tier $tier -Cards '0,1' -RR $rr -Port $port -Nproc '2' -Init $init
    $rc = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    W ($tier + ' exit=' + $rc + ' elapsed=' + $mins + 'min at ' + (Get-Date -Format 'HH:mm:ss'))
    CheckFinal $tier
}

W '=== V5 tiers pipeline done ==='
('v5 tiers done ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Set-Content -Path (Join-Path $BASE 'logs\_v5_tiers_done.txt') -Encoding UTF8
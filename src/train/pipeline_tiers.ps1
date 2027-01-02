$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$LOG = Join-Path $BASE 'logs\pipeline_tiers.log'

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

W ('=== tiers pipeline start pid=' + $PID + ' mode=DUAL-GPU serial ===')

$w = Join-Path $BASE 'tiers_worker.ps1'
$common = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $w)

$jobs = @(
    @('v4pro',   '0,1', '64', '29621', '2'),
    @('v4flash', '0,1', '32', '29622', '2'),
    @('v4air',   '0,1', '16', '29623', '2')
)

foreach ($j in $jobs) {
    $tier = $j[0]
    $init = Join-Path $BASE ('models\MingYan-4B-' + $tier)
    W ('start ' + $tier + ' cuda=' + $j[1] + ' r=' + $j[2] + ' port=' + $j[3] + ' nproc=' + $j[4])
    $p = Start-Process -FilePath 'powershell.exe' -ArgumentList ($common + @($tier, $j[1], $j[2], $j[3], $j[4], $init)) -PassThru -WindowStyle Hidden
    W ($tier + ' pid=' + $p.Id)
    $p.WaitForExit()
    W ($tier + ' exit=' + $p.ExitCode + ' at ' + (Get-Date -Format 'HH:mm:ss'))
    CheckFinal $tier
}

W '=== tiers pipeline done ==='
('tiers done ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Set-Content -Path (Join-Path $BASE 'out_mingyan_v14\_tiers_done.txt') -Encoding UTF8
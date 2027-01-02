$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$LOG = Join-Path $BASE 'logs\launch_v5.log'
$PIPE = Join-Path $BASE 'pipeline_v5.ps1'

function W($m) {
    $l = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $m
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

function GpuUsed($idx) {
    $line = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $idx) 2>$null
    $v = 99999
    [int]::TryParse(([string]$line).Trim(), [ref]$v) | Out-Null
    return $v
}

$free = @()
if (Test-Path (Join-Path $BASE 'logs\_v5_tiers_done.txt')) { $free += 'done-marker-present' }

W ('=== watcher start pid=' + $PID + ' gate=GPU-FREE (both cards < 1500 MiB) ===')

$deadline = (Get-Date).AddMinutes(150)
$go = $false
while ((Get-Date) -lt $deadline) {
    $u0 = GpuUsed 0
    $u1 = GpuUsed 1
    W ('poll GPU0=' + $u0 + ' GPU1=' + $u1 + ' MiB')
    if ($u0 -lt 1500 -and $u1 -lt 1500) {
        # require two consecutive clean polls to avoid a transient window
        Start-Sleep -Seconds 20
        $v0 = GpuUsed 0
        $v1 = GpuUsed 1
        if ($v0 -lt 1500 -and $v1 -lt 1500) {
            $go = $true
            W ('GPU free confirmed GPU0=' + $v0 + ' GPU1=' + $v1)
            break
        }
    }
    Start-Sleep -Seconds 30
}

if (-not $go) {
    W 'TIMEOUT: GPU never became free, pipeline NOT started'
    exit 1
}

W 'starting pipeline_v5.ps1'
$proc = Start-Process -FilePath 'powershell.exe' `
    -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PIPE) `
    -PassThru -WindowStyle Hidden
if ($proc) {
    W ('pipeline pid=' + $proc.Id)
    Write-Output ('PIPELINE PID=' + $proc.Id)
} else {
    W 'ERROR: Start-Process returned null'
    exit 2
}
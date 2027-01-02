$ErrorActionPreference = 'Continue'
$BASE = 'F:\mingyan'
$LOG = Join-Path $BASE 'logs\launch_v5.log'
$S1LOG = Join-Path $BASE 'foundation\runs\s1\run.log'
$S1PID = 67672

function W($m) {
    $l = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $m
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

W ('=== watcher start pid=' + $PID + ' waiting for S1 (pid ' + $S1PID + ') to finish ===')

# 1) 等 S1 自研底座预训练进程结束（最多 90 分钟）
$deadline = (Get-Date).AddMinutes(90)
while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Id $S1PID -ErrorAction SilentlyContinue
    if (-not $p) {
        W 'S1 process gone'
        break
    }
    Start-Sleep -Seconds 30
}

# 2) 等 GPU0 显存释放（最多 10 分钟）
$t2 = (Get-Date).AddMinutes(10)
while ((Get-Date) -lt $t2) {
    $line = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) 2>$null
    $used = 0
    [int]::TryParse(([string]$line).Trim(), [ref]$used) | Out-Null
    W ('GPU0 used=' + $used + ' MiB')
    if ($used -lt 2000) { break }
    Start-Sleep -Seconds 20
}

# 3) 启动 V5 三档续训（双卡串行）
W 'starting pipeline_v5.ps1'
$pipe = Join-Path $BASE 'pipeline_v5.ps1'
$proc = Start-Process -FilePath 'powershell.exe' `
    -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $pipe) `
    -PassThru -WindowStyle Hidden
W ('pipeline pid=' + $proc.Id)
Write-Output ('PIPELINE PID=' + $proc.Id)
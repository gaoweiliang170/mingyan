$ErrorActionPreference = "Continue"
$py = "F:\env\python311\python.exe"
$logdir = "F:\mingyan\logs"
$mark = "F:\mingyan\out_mingyan_v10\_pipeline_done.txt"

$env:HF_HOME = "F:\env\hf"
$env:TMP = "F:\env\temp"
$env:TEMP = "F:\env\temp"
$env:TORCH_HOME = "F:\env\torch"
$env:PYTHONIOENCODING = "utf-8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Log($m) {
  $t = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  "$t $m" | Out-File -Encoding utf8 "$logdir\watcher_v10.log" -Append
}

Log "watcher started, waiting train pid 31560"
$deadline = (Get-Date).AddHours(10)
while ((Get-Date) -lt $deadline) {
  $p = Get-Process -Id 31560 -ErrorAction SilentlyContinue
  if (-not $p) { break }
  Start-Sleep -Seconds 30
}
Log "train process gone"
Start-Sleep -Seconds 60

$adapt = "F:\mingyan\out_mingyan_v10\final"
if (-not (Test-Path (Join-Path $adapt "adapter_config.json"))) {
  Log "final missing, fallback to latest ckpt"
  $ck = Get-ChildItem "F:\mingyan\out_mingyan_v10" -Directory -Filter "ckpt-*" -ErrorAction SilentlyContinue | Sort-Object { [int]($_.Name -replace "ckpt-","") } -Descending | Select-Object -First 1
  if ($ck) { $adapt = $ck.FullName }
}
$env:ADAPT = $adapt
$env:OUTDIR = "F:\mingyan\out_mingyan_v10"
Log ("infer begin adapt=" + $adapt)
& $py "F:\mingyan\infer_v9.py" *> "$logdir\infer_v10.out"
$ok = Test-Path "F:\mingyan\out_mingyan_v10\infer_report.json"
Log ("infer done ok=" + $ok)
"adapter=$adapt" | Out-File -Encoding utf8 $mark -Append
"infer_ok=$ok" | Out-File -Encoding utf8 $mark -Append
"infer_report=F:\mingyan\out_mingyan_v10\infer_report.txt" | Out-File -Encoding utf8 $mark -Append
"train_log=F:\mingyan\logs\train_v10.log" | Out-File -Encoding utf8 $mark -Append
"finished_at=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -Encoding utf8 $mark -Append

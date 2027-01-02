$ErrorActionPreference = 'Continue'
$py = 'F:\env\python311\python.exe'
$logdir = 'F:\mingyan\logs'
$out = 'F:\mingyan\out_mingyan_v13'
$pipeLog = Join-Path $logdir 'pipeline_v13.log'
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $pipeLog -Append -Encoding utf8 }

$env:HF_HOME = 'F:\env\hf'
$env:HF_HUB_CACHE = 'F:\env\hf'
$env:TMP = 'F:\env\temp'
$env:TEMP = 'F:\env\temp'
$env:TORCH_HOME = 'F:\env\torch'
$env:XDG_CACHE_HOME = 'F:\env\cache'
$env:PYTHONIOENCODING = 'utf-8'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '12'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:USE_LIBUV = '0'
$env:MASTER_ADDR = '127.0.0.1'
$env:MASTER_PORT = '29515'
$env:NPROC = '2'

$env:DATA = 'F:\mingyan\data\mingyan_train_v13.jsonl'
$env:CACHE = 'F:\mingyan\cache\v13_packed_1536.npy'
$env:OUT = $out
$env:LOG = Join-Path $logdir 'train_v13.log'
$env:BS = '2'
$env:GA = '2'
$env:EPOCHS = '1'
$env:LR = '0.00002'
$env:MAXLEN = '1536'
$env:MAX_STEPS = '0'
$env:TIME_BUDGET_H = '12.0'
$env:SAVE_EVERY = '150'
$env:NW = '3'
$env:CPU_THREADS = '24'
$env:LOSS_SCALE = '256'
$env:INIT_ADAPTER = 'F:\mingyan\out_mingyan_v12\final'

Log "=== pipeline v13 start pid=$PID ==="

$ka = Start-Process -FilePath $py -ArgumentList 'F:\mingyan\keepawake.py' -WindowStyle Hidden -PassThru
Log ("keepawake pid=" + $ka.Id)

Log "train begin"
& $py 'F:\mingyan\train_mingyan_v10_ddp.py' *> (Join-Path $logdir 'train_v13.out')
Log ("train exit code=" + $LASTEXITCODE)
Start-Sleep -Seconds 45

$adapt = Join-Path $out 'final'
if (-not (Test-Path (Join-Path $adapt 'adapter_config.json'))) {
    $ck = Get-ChildItem $out -Directory -Filter 'ckpt-*' -ErrorAction SilentlyContinue | Sort-Object { [int]($_.Name -replace 'ckpt-','') } -Descending | Select-Object -First 1
    if ($ck) { $adapt = $ck.FullName }
}
$env:ADAPT = $adapt
$env:OUTDIR = $out
Log ("infer begin adapt=" + $adapt)
& $py 'F:\mingyan\tools\infer_v12.py' *> (Join-Path $logdir 'infer_v13.out')
$ok = Test-Path (Join-Path $out 'infer_report.txt')
Log ("infer done ok=" + $ok)

$mark = Join-Path $out '_pipeline_done.txt'
"adapter=$adapt" | Out-File -Encoding utf8 $mark
"infer_ok=$ok" | Out-File -Encoding utf8 $mark -Append
"infer_report=$out\infer_report.txt" | Out-File -Encoding utf8 $mark -Append
("finished_at=" + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Out-File -Encoding utf8 $mark -Append

if ($ka -and -not $ka.HasExited) { try { $ka.Kill() } catch {} }
Log "=== pipeline v13 done ==="
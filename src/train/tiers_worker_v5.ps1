param(
    [Parameter(Mandatory=$true)][string]$Tier,
    [Parameter(Mandatory=$true)][string]$Cards,
    [Parameter(Mandatory=$true)][string]$RR,
    [Parameter(Mandatory=$true)][string]$Port,
    [Parameter(Mandatory=$true)][string]$Nproc,
    [Parameter(Mandatory=$true)][string]$Init
)

# MingYan V5 continuation worker (same three tiers: v4pro / v4flash / v4air)
# DATA/CACHE -> v5mix ; LR 3e-5 -> 8e-5 cosine ; INIT_ADAPTER -> previous -t weights

$BASE = 'F:\mingyan'
$PY = 'F:\env\python311\python.exe'

$env:CUDA_VISIBLE_DEVICES = $Cards
$env:USE_LIBUV = '0'
$env:MASTER_ADDR = '127.0.0.1'
$env:MASTER_PORT = $Port
$env:NPROC = $Nproc

$env:TIER = $Tier
$env:LORA_R = $RR
$env:LORA_ALPHA = $RR
$env:INIT_ADAPTER = $Init

$env:DATA = Join-Path $BASE 'data\mingyan_train_v5mix.jsonl'
$env:CACHE = Join-Path $BASE 'cache\v5mix_packed_1024.npy'
$env:OUT = Join-Path $BASE ('out_' + $Tier)
$env:LOG = Join-Path $BASE ('logs\train_' + $Tier + '.log')

$env:BS = '2'
$env:GA = '4'
$env:EPOCHS = '1'
$env:LR = '8e-5'
$env:SCHED = 'cosine'
$env:WARMUP = '200'
$env:MIN_LR_RATIO = '0.05'
$env:MAXLEN = '1024'
$env:SAVE_EVERY = '300'
$env:NW = '2'
$env:TIME_BUDGET_H = '0'
$env:LOSS_SCALE = '256'

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = 'F:\env\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'true'
$env:TMP = 'F:\env\tmp'
$env:TEMP = 'F:\env\tmp'
$env:PIP_CACHE_DIR = 'F:\env\pipcache'

$outFile = Join-Path $BASE ('logs\train_' + $Tier + '.out')
& $PY (Join-Path $BASE 'train_v4tier.py') *>> $outFile
exit $LASTEXITCODE
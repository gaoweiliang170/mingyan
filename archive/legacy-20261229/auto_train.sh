#!/bin/bash
# 铭言自动联网训练：无人值守 · 断点续训 · 跑完自动合并打包上传
# 用法：tmux new -s train 'bash /root/mingyan/auto_train.sh'
#      或：setsid nohup bash /root/mingyan/auto_train.sh >/dev/null 2>&1 &
set -uo pipefail

BASE="${BASE:-/root/mingyan}"
DATA="${DATA:-$BASE/data/sample.jsonl}"
OUT="${OUT:-$BASE/out}"
MODEL="${MODEL:-Qwen/Qwen2-1.5B-Instruct}"
EPOCHS="${EPOCHS:-3}"
BS="${BS:-8}"
GA="${GA:-2}"
MAXLEN="${MAXLEN:-2048}"
MAX_RETRY="${MAX_RETRY:-3}"
DATASET_REPO="${DATASET_REPO:-}"
REPO_ID="${REPO_ID:-gaoweiliang170/MingYan-1.5B}"

LOG="$BASE/auto_train.log"
STATUS="$BASE/status.json"
mkdir -p "$BASE" "$BASE/data" "$OUT"
export MODELSCOPE_CACHE="$BASE/.cache"

log(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; echo "[$(date '+%F %T')] $*"; }
set_status(){ printf '{"stage":"%s","time":"%s","detail":"%s"}\n' "$1" "$(date '+%F %T')" "$2" > "$STATUS"; }

log "===== 自动训练启动 ====="
set_status "init" "启动"

# 1. 环境自检
python3 - <<'PY' >> "$LOG" 2>&1
import torch, sys
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_GPU")
sys.exit(0 if torch.cuda.is_available() else 1)
PY
if [ $? -ne 0 ]; then log "✗ 无可用 GPU，退出"; set_status "fail" "无GPU"; exit 1; fi
command -v swift >/dev/null || { log "✗ swift 未安装"; set_status "fail" "无swift"; exit 1; }
log "✓ 环境就绪"

# 2. 联网拉数据集（可选）
if [ -n "$DATASET_REPO" ]; then
  log "↓ 从魔搭拉取数据集 $DATASET_REPO"
  ms download --dataset "$DATASET_REPO" --local_dir "$BASE/data_raw" >> "$LOG" 2>&1 || log "! 数据集下载失败，继续用本地数据"
fi

# 3. 数据检查
DATASET_ID="${DATASET_ID:-}"
if [ -n "$DATASET_ID" ]; then
  DATASET="$DATASET_ID"
  log "✓ 使用在线数据集 $DATASET"
  set_status "data_ok" "在线:$DATASET"
else
if [ ! -f "$DATA" ]; then
  for f in "$BASE"/data/*.jsonl "$BASE"/*.jsonl "$BASE"/data_raw/*.jsonl; do
    [ -f "$f" ] && DATA="$f" && break
  done
fi
[ -f "$DATA" ] || { log "✗ 找不到数据；放一份 .jsonl 到 $BASE/data/"; set_status "fail" "无数据"; exit 1; }
N=$(python3 - "$DATA" <<'PY'
import json, sys
p = sys.argv[1]; n = 0; bad = 0
for line in open(p, encoding="utf-8"):
    line = line.strip()
    if not line: continue
    try:
        d = json.loads(line)
        assert any(m.get("role") == "assistant" for m in d.get("messages", []))
        n += 1
    except Exception:
        bad += 1
print(n if bad == 0 else -bad)
PY
)
if [ "$N" -le 0 ]; then log "✗ 数据格式有问题（不良样本 ${N#-} 条）"; set_status "fail" "数据格式错误"; exit 1; fi
log "✓ 数据 $N 条：$DATA"
set_status "data_ok" "$N 条"
fi

# 4. 模型检查（缓存命中则不联网）
if ! ls "$BASE"/.cache/models/Qwen/Qwen2-1.5B-Instruct >/dev/null 2>&1 && \
   ! ls "$BASE"/.cache/models/Qwen--Qwen2-1.5B-Instruct >/dev/null 2>&1; then
  log "↓ 下载模型 $MODEL"
  ms download "$MODEL" --local_dir "$BASE/.cache/models/Qwen--Qwen2-1.5B-Instruct" >> "$LOG" 2>&1
fi
log "✓ 模型缓存就绪"

# 5. 断点续训循环
CKPT=$(ls -d "$OUT"/*/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$CKPT" ] && log "↻ 发现检查点，将从 $CKPT 续训"

for i in $(seq 1 "$MAX_RETRY"); do
  set_status "training" "第 $i 次尝试"
  log "▶ 训练开始（第 $i 次，epoch=$EPOCHS bs=$BS ga=$GA len=$MAXLEN）"
  ARGS=(swift sft --model "$MODEL" --tuner_type lora --dataset "${DATASET:-$DATA}"
        --num_train_epochs "$EPOCHS" --per_device_train_batch_size "$BS"
        --gradient_accumulation_steps "$GA" --max_length "$MAXLEN"
        --lora_rank "${RANK:-16}" --torch_dtype bfloat16 --output_dir "$OUT"
        --logging_steps 10 --save_steps "${SAVE_STEPS:-200}" --save_total_limit 2)
  [ -n "$CKPT" ] && ARGS+=(--resume_from_checkpoint "$CKPT")
  "${ARGS[@]}" >> "$LOG" 2>&1
  RC=$?
  if [ $RC -eq 0 ]; then log "✓ 训练完成"; break; fi
  log "✗ 第 $i 次异常退出（rc=$RC），准备续训"
  CKPT=$(ls -d "$OUT"/*/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
  sleep 20
done

CKPT=$(ls -d "$OUT"/*/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$CKPT" ] || { log "✗ 没有产出检查点"; set_status "fail" "无检查点"; exit 1; }

# 6. 合并
set_status "merging" "$CKPT"
log "⚙ 合并 LoRA → $OUT/merged"
swift export --model "$MODEL" --adapters "$CKPT" --merge_lora true --output_dir "$OUT/merged" >> "$LOG" 2>&1
[ -d "$OUT/merged" ] || { log "✗ 合并失败"; set_status "fail" "合并失败"; exit 1; }
log "✓ 合并完成"

# 7. 打包
PKG="$BASE/mingyan_lora_$(date +%m%d%H%M).tar.gz"
if [ "${PACK:-1}" = "0" ]; then
  log "· PACK=0，跳过打包（合并模型已在 $OUT/merged）"
else
  tar czf "$PKG" -C "$OUT" merged 2>>"$LOG"
  log "✓ 打包 $(du -h "$PKG" | cut -f1) → $PKG"
fi

# 8. 自动上传（有令牌才做）
if [ -n "${MS_TOKEN:-}" ]; then
  set_status "uploading" "$REPO_ID"
  log "↑ 上传到魔搭 $REPO_ID"
  MODELSCOPE_API_TOKEN="$MS_TOKEN" ms upload "$OUT/merged" "$REPO_ID" >> "$LOG" 2>&1 \
    && log "✓ 上传成功" || log "! 上传失败，产物保留在 $PKG"
else
  log "· 未设置 MS_TOKEN，跳过上传"
fi

set_status "done" "$PKG"
log "===== 全部完成 ====="

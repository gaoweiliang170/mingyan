#!/bin/bash
# 铭言 MingYan 1.5B · RTX 4090 LoRA 微调（ms-swift 4.x 用 --tuner_type）
set -e
BASE=/root/mingyan
DATA="${DATA:-$BASE/data/sample.jsonl}"
OUT="${OUT:-$BASE/out}"
EPOCHS="${EPOCHS:-3}"
mkdir -p "$OUT"
export MODELSCOPE_CACHE="$BASE/.cache"

echo "[1/3] 数据检查"
python3 - "$DATA" <<'PY'
import json, sys
p = sys.argv[1]
n = 0
for line in open(p, encoding="utf-8"):
    line = line.strip()
    if not line: continue
    d = json.loads(line)
    assert any(m.get("role") == "assistant" for m in d["messages"]), line[:80]
    n += 1
print("样本数:", n)
PY

echo "[2/3] 开始训练"
swift sft \
  --model Qwen/Qwen2-1.5B-Instruct \
  --tuner_type lora \
  --dataset "$DATA" \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 2 \
  --learning_rate 1e-4 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --max_length 2048 \
  --torch_dtype bfloat16 \
  --output_dir "$OUT" \
  --logging_steps 5 \
  --save_steps 200 \
  --save_total_limit 2

echo "[3/3] 合并 LoRA"
CKPT=$(ls -d "$OUT"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
swift export --adapters "$CKPT" --merge_lora true --output_dir "$OUT/merged"
echo "完成: $OUT/merged"

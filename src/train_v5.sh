#!/bin/bash
# 铭言 MingYan v5：Qwen3-4B-Instruct-2507 底座 + 业务语料 + 日常对话 + 通用中文指令
set -uo pipefail
BASE=/root/mingyan
OUT=$BASE/out_mingyan_v5
DATA=$BASE/data/mingyan_train_v5.jsonl
MODEL=$BASE/.cache/models/Qwen--Qwen3-4B-Instruct-2507/snapshots/master
LOG=$BASE/train_v5.log
export MODELSCOPE_CACHE=$BASE/.cache
mkdir -p "$OUT"

log(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "===== 铭言 v5 训练启动 ====="
log "数据: $DATA ($(wc -l < "$DATA") 条)"
echo '{"stage":"training"}' > "$BASE/status_v5.json"

swift sft \
  --model "$MODEL" \
  --tuner_type lora \
  --dataset "$DATA" \
  --num_train_epochs "${EPOCHS:-1}" \
  --per_device_train_batch_size "${BS:-2}" \
  --gradient_accumulation_steps "${GA:-4}" \
  --learning_rate "${LR:-1e-4}" \
  --lora_rank "${RANK:-32}" \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --max_length 1024 \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --output_dir "$OUT" \
  --logging_steps 10 \
  --save_steps 400 \
  --save_total_limit 2 >> "$LOG" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  log "✗ 训练失败 rc=$RC"
  echo '{"stage":"fail","detail":"train_rc_'$RC'"}' > "$BASE/status_v5.json"
  exit $RC
fi

CKPT=$(ls -d "$OUT"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
[ -n "$CKPT" ] || { log "✗ 无检查点"; echo '{"stage":"fail","detail":"no_ckpt"}' > "$BASE/status_v5.json"; exit 1; }
log "✓ 训练完成: $CKPT"

echo '{"stage":"merging"}' > "$BASE/status_v5.json"
log "⚙ 合并 LoRA"
swift export --model "$MODEL" --adapters "$CKPT" --merge_lora true \
  --output_dir "$OUT/merged" >> "$LOG" 2>&1
if [ ! -f "$OUT/merged/config.json" ]; then
  log "✗ 合并失败"
  echo '{"stage":"fail","detail":"merge"}' > "$BASE/status_v5.json"
  exit 1
fi
log "✓ 合并完成: $OUT/merged"

log "===== 推理自检 ====="
python3 - "$OUT/merged" >> "$LOG" 2>&1 <<'PY'
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = sys.argv[1]
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
qs = ["你是谁", "介绍一下你们公司", "今天心情不好", "有什么好办法早睡吗", "帮我写一句新品发布的宣传语"]
for q in qs:
    msg = [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda:0")
    out = m.generate(**ids, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
    print("Q:", q)
    print("A:", tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()[:500])
    print("-" * 40)
PY

log "✓ 自检完成"
echo '{"stage":"done","model":"/root/mingyan/out_mingyan_v5/merged"}' > "$BASE/status_v5.json"
log "===== 全部完成 ====="

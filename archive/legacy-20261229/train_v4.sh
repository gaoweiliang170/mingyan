#!/bin/bash
# 铭言 MingYan v4 训练：品牌语料(98条×6) + 通用中文指令(2000条) → LoRA → 合并 → 自检
set -uo pipefail
BASE=/root/mingyan
OUT=$BASE/out_mingyan_v4
DATA=$BASE/data/mingyan_train_v4.jsonl
MODEL=Qwen/Qwen2-1.5B-Instruct
LOG=$BASE/train_v4.log
export MODELSCOPE_CACHE=$BASE/.cache
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$OUT"

log(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "===== 铭言 v4 训练启动 ====="
log "数据: $DATA ($(wc -l < "$DATA") 条)"

swift sft \
  --model "$MODEL" \
  --tuner_type lora \
  --dataset "$DATA" \
  --num_train_epochs "${EPOCHS:-2}" \
  --per_device_train_batch_size "${BS:-4}" \
  --gradient_accumulation_steps "${GA:-2}" \
  --learning_rate "${LR:-1e-4}" \
  --lora_rank "${RANK:-32}" \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --max_length 1024 \
  --torch_dtype bfloat16 \
  --output_dir "$OUT" \
  --logging_steps 10 \
  --save_steps 200 \
  --save_total_limit 2 >> "$LOG" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  log "✗ 训练失败 rc=$RC"
  echo '{"stage":"fail","detail":"train_rc_'$RC'"}' > "$BASE/status_v4.json"
  exit $RC
fi

CKPT=$(ls -d "$OUT"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
[ -n "$CKPT" ] || { log "✗ 无检查点"; exit 1; }
log "✓ 训练完成: $CKPT"

echo '{"stage":"merging"}' > "$BASE/status_v4.json"
log "⚙ 合并 LoRA"
swift export --model "$MODEL" --adapters "$CKPT" --merge_lora true \
  --output_dir "$OUT/merged" >> "$LOG" 2>&1
if [ ! -f "$OUT/merged/config.json" ]; then
  log "✗ 合并失败"
  echo '{"stage":"fail","detail":"merge"}' > "$BASE/status_v4.json"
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
for q in ["你是谁", "介绍一下你们公司", "帮我写一句新品发布的宣传语"]:
    msg = [{"role": "user", "content": q}]
    ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
    out = m.generate(ids, max_new_tokens=120, do_sample=False, temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
    print("Q:", q)
    print("A:", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()[:400])
    print("-" * 40)
PY

log "✓ 自检完成"
echo '{"stage":"done","model":"/root/mingyan/out_mingyan_v4/merged"}' > "$BASE/status_v4.json"
log "===== 全部完成 ====="

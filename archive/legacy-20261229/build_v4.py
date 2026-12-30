import json
import os
import random

from datasets import Dataset

BASE = "/root/mingyan"
ALPACA = ("/root/mingyan/.cache/datasets/AI-ModelScope___alpaca-gpt4-data-zh/"
          "default-227cda14dfde522c/0.0.0/master/alpaca-gpt4-data-zh-train.arrow")

brand = []
seen = set()
for rel in ("data/mingyan_sft.jsonl", "data/mingyan_sft_v3.jsonl"):
    p = os.path.join(BASE, rel)
    if not os.path.exists(p):
        continue
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        msgs = d.get("messages") or d.get("conversations")
        if not msgs or not isinstance(msgs, list):
            continue
        # 统一为 messages 结构
        norm = []
        for m in msgs:
            role = m.get("role") or m.get("from")
            content = m.get("content") or m.get("value") or ""
            role = {"human": "user", "gpt": "assistant", "system": "system"}.get(role, role)
            if role in ("user", "assistant", "system") and content.strip():
                norm.append({"role": role, "content": content.strip()})
        if not any(m["role"] == "assistant" for m in norm):
            continue
        key = next((m["content"] for m in norm if m["role"] == "user"), "")
        if not key or key in seen:
            continue
        seen.add(key)
        brand.append({"messages": norm})

print("品牌语料去重后:", len(brand), flush=True)

REP = 6
mixed = [dict(b) for b in brand for _ in range(REP)]

ds = Dataset.from_file(ALPACA)
print("alpaca 总量:", len(ds), flush=True)
random.seed(42)
picked = random.sample(range(len(ds)), min(2000, len(ds)))
added = 0
for i in picked:
    r = ds[int(i)]
    q = (r.get("instruction") or "").strip()
    inp = (r.get("input") or "").strip()
    a = (r.get("output") or "").strip()
    if not q or not a:
        continue
    user = q if not inp else (q + "\n" + inp)
    mixed.append({"messages": [{"role": "user", "content": user},
                               {"role": "assistant", "content": a}]})
    added += 1

random.shuffle(mixed)
out = os.path.join(BASE, "data/mingyan_train_v4.jsonl")
with open(out, "w", encoding="utf-8") as w:
    for m in mixed:
        w.write(json.dumps(m, ensure_ascii=False) + "\n")

print("通用指令:", added, flush=True)
print("总计:", len(mixed), "->", out, flush=True)

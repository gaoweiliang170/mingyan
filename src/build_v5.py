import json, os, random
from datasets import Dataset

BASE = "/root/mingyan"
ALPACA = ("/root/mingyan/.cache/datasets/AI-ModelScope___alpaca-gpt4-data-zh/"
          "default-227cda14dfde522c/0.0.0/master/alpaca-gpt4-data-zh-train.arrow")

brand, seen = [], set()
for rel in ("data/mingyan_sft.jsonl", "data/mingyan_sft_v3.jsonl"):
    fp = os.path.join(BASE, rel)
    if not os.path.exists(fp):
        continue
    for line in open(fp, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        msgs = d.get("messages") or d.get("conversations")
        if not msgs:
            continue
        norm = []
        for m in msgs:
            role = m.get("role") or m.get("from")
            content = m.get("content") or m.get("value") or ""
            role = {"human": "user", "gpt": "assistant"}.get(role, role)
            if role in ("user", "assistant", "system") and content.strip():
                norm.append({"role": role, "content": content.strip()})
        if not any(m["role"] == "assistant" for m in norm):
            continue
        key = next((m["content"] for m in norm if m["role"] == "user"), "")
        if not key or key in seen:
            continue
        seen.add(key)
        brand.append({"messages": norm})
print("品牌语料:", len(brand), flush=True)

mixed = [dict(b) for b in brand for _ in range(8)]

daily = []
fp = os.path.join(BASE, "data/daily_chat.jsonl")
for line in open(fp, encoding="utf-8"):
    line = line.strip()
    if line:
        daily.append(json.loads(line))
print("日常对话:", len(daily), flush=True)
mixed += [dict(d) for d in daily for _ in range(5)]

ds = Dataset.from_file(ALPACA)
print("alpaca 总量:", len(ds), flush=True)
random.seed(2026)
picked = random.sample(range(len(ds)), min(8000, len(ds)))
added = 0
for i in picked:
    r = ds[int(i)]
    q = (r.get("instruction") or "").strip()
    inp = (r.get("input") or "").strip()
    a = (r.get("output") or "").strip()
    if not q or not a or len(a) < 15:
        continue
    if ("作为一个语言模型" in a) or ("作为AI语言模型" in a) or a.startswith("我无法"):
        continue
    user = q if not inp else (q + "\n" + inp)
    mixed.append({"messages": [{"role": "user", "content": user},
                               {"role": "assistant", "content": a}]})
    added += 1

random.shuffle(mixed)
out = os.path.join(BASE, "data/mingyan_train_v5.jsonl")
with open(out, "w", encoding="utf-8") as w:
    for m in mixed:
        w.write(json.dumps(m, ensure_ascii=False) + "\n")
print("通用指令:", added, flush=True)
print("总计:", len(mixed), "->", out, flush=True)

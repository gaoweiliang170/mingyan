#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8：身份语料全保留 + 闲聊 + firefly 按类型配额精选，约 7.9 万条。"""
import importlib.util, json, random, re
from collections import Counter, defaultdict

FIREFLY = "/hy-tmp/mingyan/data/firefly/firefly-train-1.1M.jsonl"
DAILY = "/hy-tmp/mingyan/data/daily_chat.jsonl"
DST = "/hy-tmp/mingyan/data/mingyan_train_v8.jsonl"
random.seed(20261230)

spec = importlib.util.spec_from_file_location("bv7", "/hy-tmp/mingyan/build_v7.py")
bv7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bv7)
SYS_P = bv7.SYS_P

QUOTA = {
    "BELLE": 18000, "Cot": 8000, "ProductDesc": 6000, "AncientPoem": 2000,
    "OpenQA": 7000, "JinYongGeneration": 2000, "Summary": 5000,
    "LyricGeneration": 2000, "MusicComment": 2000, "Translation": 4500,
    "TextCorrection": 5000, "Composition": 4300, "KeywordRecognition": 3000,
    "ClassicalChinese": 1500, "Couplet": 800, "Dictionary": 1500, "MRC": 3300,
    "StoryGeneration": 1500, "NER": 1600, "Program": 124, "ProseGeneration": 80,
}
CJK = re.compile(r"[\u4e00-\u9fff]")

def quality_ok(inp, tgt):
    t = (tgt or "").strip(); i = (inp or "").strip()
    if len(t) < 15 or len(t) > 1200 or len(i) > 1500:
        return False
    if len(CJK.findall(t)) == 0 and not re.search(r"[a-zA-Z]{3,}", t):
        return False
    if len(set(t)) < 8 or re.search(r"(.)\1{12,}", t) or t.count("http") > 2:
        return False
    return True

# 身份/能力语料
rows = []
for q, a in bv7.IDENTITY_QA + bv7.CAPABILITY_QA:
    rows.append({"messages": [{"role": "system", "content": SYS_P},
                              {"role": "user", "content": q},
                              {"role": "assistant", "content": a}]})
for conv in bv7.IDENTITY_MULTI:
    msgs = [{"role": "system", "content": SYS_P}]
    for u, a in conv:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    rows.append({"messages": msgs})
n_id = len(rows)

# 闲聊
n_daily = 0
for line in open(DAILY, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    d = json.loads(line)
    m = [x for x in (d.get("messages") or []) if x.get("role") != "system"]
    if m and any(x["role"] == "assistant" for x in m):
        rows.append({"messages": m})
        n_daily += 1

# firefly 分层
buckets = defaultdict(list)
full = Counter()
for line in open(FIREFLY, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    k = d.get("kind")
    full[k] += 1
    if k not in QUOTA:
        continue
    q = d.get("input") or ""; a = d.get("target") or ""
    if not quality_ok(q, a):
        continue
    buckets[k].append((q.strip(), a.strip()))

stat = []
for k, cap in QUOTA.items():
    pool = buckets[k]
    random.shuffle(pool)
    take = pool[:cap]
    for q, a in take:
        item = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        if random.random() < 0.5:
            item = [{"role": "system", "content": SYS_P}] + item
        rows.append({"messages": item})
    stat.append((k, len(take), len(pool)))

random.shuffle(rows)
with open(DST, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"身份={n_id} 闲聊={n_daily} 总={len(rows)}")
print("类型 入选/合格池: " + ", ".join(f"{k}:{a}/{b}" for k, a, b in stat))

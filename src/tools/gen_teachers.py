# -*- coding: utf-8 -*-
"""三底座教师蒸馏：DeepSeek / ChatGPT 云端底座为铭言生成训练样本。

用法：
  python gen_teachers.py --dry-run                 只检查配置与种子，不联网
  python gen_teachers.py --provider deepseek --limit 500 --workers 8
  python gen_teachers.py --provider all --limit 500 --workers 8

输出：F:\mingyan\data\teacher_<provider>.jsonl
每条：{"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}],
       "task":"tool|identity|anti_halluc|math|general","teacher":"deepseek","model":"..."}
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = r"F:\mingyan"
CFG = os.path.join(BASE, "data", "backend.json")
SRC = [
    os.path.join(BASE, "data", "mingyan_train_v4mix.jsonl"),
    os.path.join(BASE, "data", "mingyan_train_v8.jsonl"),
]
OUT_DIR = os.path.join(BASE, "data")

SYS_MINGYAN = (
    "你是铭言（MingYan），一个可以调用本地工具的 Windows 桌面 AI 助手。"
    "遇到需要读取文件、执行命令、联网、截屏等操作时，必须输出工具调用标签 "
    "<tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要声称自己无法读取或无法联网。"
    "需要推理时把过程写在 <think>...</think> 内。"
)

CLASSIFY = [
    ("tool", ("<tool>", "</tool>")),
    ("identity", ("我是铭言", "铭言", "MingYan")),
    ("anti_halluc", ("不知道", "以官方为准", "无法确认", "未提供")),
    ("math", ("\\boxed", "答案", "元", "小时")),
]

_lock = threading.Lock()
_done = {"n": 0}


def load_providers():
    with open(CFG, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = raw
    try:
        sys.path.insert(0, os.path.join(BASE, "app"))
        from engine import _normalize_cfg
        cfg = _normalize_cfg(raw)
    except Exception as e:
        print("[warn] 归一化失败，按原始结构读取：%s" % e)
    prov = cfg.get("providers") or {}
    if not prov:  # 兼容旧结构
        prov = {"deepseek": {"kind": "cloud", "label": "DeepSeek 底座",
                             "base_url": cfg.get("base_url", ""),
                             "model": cfg.get("model", ""),
                             "api_key": cfg.get("api_key", ""),
                             "enabled": bool(cfg.get("enabled"))}}
    return cfg, prov


def usable(providers, only=None):
    out = {}
    for k, p in providers.items():
        if p.get("kind") == "local":
            continue
        if only and only != "all" and k != only:
            continue
        if not (p.get("api_key") and p.get("base_url")):
            print("[skip] %s 缺少 api_key/base_url" % k)
            continue
        out[k] = p
    return out


def collect_seeds(limit):
    """从已有训练数据抽取 user 提示，按类别轮转，保持比例均衡。"""
    buckets = {}
    for path in SRC:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                msgs = row.get("messages") or row.get("conversations") or []
                user = ""
                sysm = ""
                for m in msgs:
                    r = m.get("role") or m.get("from")
                    if r == "user" or r == "human":
                        user = m.get("content") or m.get("value") or ""
                    elif r in ("system",):
                        sysm = m.get("content") or ""
                if not user or len(user) < 8:
                    continue
                tag = "general"
                for name, keys in CLASSIFY:
                    if any(k in user for k in keys):
                        tag = name
                        break
                if "<tool>" in user or "工具" in user:
                    tag = "tool"
                buckets.setdefault(tag, []).append({"user": user, "system": sysm})
    seeds = []
    order = ["tool", "identity", "anti_halluc", "math", "general"]
    random.seed(20270102)
    for tag in order:
        arr = buckets.get(tag, [])
        if not arr:
            continue
        random.shuffle(arr)
        take = max(20, limit // len(order))
        seeds.extend([dict(x, task=tag) for x in arr[:take]])
    random.shuffle(seeds)
    return seeds[:limit] if limit else seeds


def ask(provider, p, item, timeout=180):
    url = str(p["base_url"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": p.get("model", ""),
        "messages": [
            {"role": "system", "content": SYS_MINGYAN},
            {"role": "user", "content": item["user"]},
        ],
        "temperature": 0.3,
        "max_tokens": 900,
    }
    headers = {"Authorization": "Bearer " + str(p["api_key"]), "Content-Type": "application/json"}
    last = ""
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                text = data["choices"][0]["message"]["content"].strip()
                if text:
                    return text, ""
                last = "empty content"
            else:
                last = "HTTP %s %s" % (r.status_code, r.text[:200])
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e)
        time.sleep(1.5 * (attempt + 1))
    return None, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="all")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg, providers = load_providers()
    print("底座清单：", ", ".join("%s(%s)" % (k, v.get("label", k)) for k, v in providers.items()))
    act = cfg.get("active", "qwen")
    print("当前激活底座：", act)
    todo = usable(providers, args.provider)
    print("可用云端底座：", list(todo.keys()) or "无")

    seeds = collect_seeds(args.limit)
    from collections import Counter
    print("种子数量：%d 分布：%s" % (len(seeds), dict(Counter(s["task"] for s in seeds))))

    if args.dry_run or not todo:
        if not todo:
            print("\n[阻塞] 没有可用的云端底座。请先在软件底座设置或 "
                  "F:\\mingyan\\data\\backend.json 填入 deepseek / chatgpt 的 api_key"
                  "（ChatGPT 还需可访问的中转 base_url，api.openai.com 在本机不可达）。")
        print("DRY-RUN 结束，未发起任何请求。")
        return 0

    for name, p in todo.items():
        out_path = os.path.join(OUT_DIR, "teacher_%s.jsonl" % name)
        print("\n=== %s -> %s  model=%s" % (name, out_path, p.get("model")))
        ok = fail = 0
        t0 = time.time()
        with open(out_path, "a", encoding="utf-8") as fo, \
                ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(ask, name, p, s): s for s in seeds}
            for i, fut in enumerate(as_completed(futs), 1):
                s = futs[fut]
                text, err = fut.result()
                if text is None:
                    fail += 1
                    if fail <= 3:
                        print("  [fail] %s | %s" % (s["task"], err))
                else:
                    ok += 1
                    fo.write(json.dumps({
                        "messages": [
                            {"role": "system", "content": SYS_MINGYAN},
                            {"role": "user", "content": s["user"]},
                            {"role": "assistant", "content": text},
                        ],
                        "task": s["task"],
                        "teacher": name,
                        "model": p.get("model", ""),
                    }, ensure_ascii=False) + "\n")
                    fo.flush()
                if i % 50 == 0:
                    print("  progress %d/%d ok=%d fail=%d %.1fs"
                          % (i, len(futs), ok, fail, time.time() - t0))
        print("=== %s done ok=%d fail=%d %.1fs" % (name, ok, fail, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
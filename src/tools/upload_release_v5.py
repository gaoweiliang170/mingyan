# -*- coding: utf-8 -*-
"""Upload V5 three-tier adapters + training/verification reports as a Release."""
import hashlib
import io
import json
import os
import sys
import time

import requests

TOK = (os.environ.get("GH_TOKEN") or
       io.open(r"F:\mingyan\.gh_token", encoding="utf-8").read().strip())
OWNER, REPO = "gaoweiliang170", "mingyan"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"
UP = f"https://uploads.github.com/repos/{OWNER}/{REPO}"
H = {"Authorization": "token " + TOK, "User-Agent": "marvis-mingyan",
     "Accept": "application/vnd.github+json"}
BASE = r"F:\mingyan"
LOGS = os.path.join(BASE, "logs")
TAG = "v1.3-v5-tiers"
REL_NAME = "铭言 MingYan V5 三档续训产物（pro / flash / air）"
TIERS = ["v4pro", "v4flash", "v4air"]


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with io.open(os.path.join(LOGS, "upload_v5.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read(p, limit=4000):
    try:
        return io.open(p, encoding="utf-8", errors="replace").read()[:limit]
    except Exception:
        return ""


def get_or_create_release(body):
    r = requests.get(f"{API}/releases", headers=H, timeout=30)
    if r.status_code == 200:
        for it in r.json():
            if it.get("tag_name") == TAG:
                log(f"release exists id={it['id']}")
                return it
    target = requests.get(API, headers=H, timeout=30).json().get("default_branch", "main")
    payload = {"tag_name": TAG, "name": REL_NAME, "body": body,
               "target_commitish": target, "draft": False, "prerelease": False}
    r = requests.post(f"{API}/releases", headers=H, json=payload, timeout=120)
    if r.status_code not in (200, 201):
        log(f"create FAILED {r.status_code} {(r.text or '')[:300]}")
        return None
    log(f"release created id={r.json()['id']}")
    return r.json()


def upload(rel, path, name):
    try:
        rr = requests.get(f"{API}/releases/{rel['id']}/assets", headers=H, timeout=30)
        existing = {a["name"] for a in rr.json()} if rr.status_code == 200 else set()
    except Exception:
        existing = set()
    if name in existing:
        log(f"skip existing {name}")
        return True
    size = os.path.getsize(path)
    log(f"uploading {name} ({size/1048576:.1f} MiB)")
    t0 = time.time()
    try:
        with open(path, "rb") as f:
            r = requests.post(f"{UP}/releases/{rel['id']}/assets?name={name}",
                              headers={**H, "Content-Type": "application/octet-stream"},
                              data=f, timeout=10800)
    except Exception as e:
        log(f"EXC {name}: {type(e).__name__} {e}")
        return False
    if r.status_code in (200, 201):
        log(f"ok {name} {time.time()-t0:.0f}s")
        return True
    log(f"FAIL {name} {r.status_code} {(r.text or '')[:200]}")
    return False


def main():
    stats = {}
    try:
        stats = json.load(io.open(os.path.join(BASE, r"data\v5mix_stats.json"), encoding="utf-8"))
    except Exception:
        pass

    entries, items = [], []
    for t in TIERS:
        fin = os.path.join(BASE, f"out_{t}", "final")
        ad = os.path.join(fin, "adapter_model.safetensors")
        cfg = os.path.join(fin, "adapter_config.json")
        if not os.path.isfile(ad):
            log(f"{t}: final adapter missing")
            continue
        s = sha256(ad)
        mb = os.path.getsize(ad) / 1048576
        entries.append({"tier": t, "bytes": os.path.getsize(ad), "sha256": s, "mib": round(mb, 1)})
        items.append((ad, f"{t}-lora-adapter_model.safetensors"))
        if os.path.isfile(cfg):
            items.append((cfg, f"{t}-adapter_config.json"))
        lg = os.path.join(LOGS, f"train_{t}.log")
        if os.path.isfile(lg) and os.path.getsize(lg) < (200 << 20):
            items.append((lg, f"{t}-train.log"))
        for fn, dn in [(("infer_report.txt"), f"{t}-infer_report.txt"),
                       (("infer_report.json"), f"{t}-infer_report.json")]:
            p = os.path.join(BASE, f"out_{t}", fn)
            if os.path.isfile(p):
                items.append((p, dn))

    body = "\n".join([
        "## 铭言 MingYan V5 三档续训（pro / flash / air）",
        "",
        "版本线不变，仍为 v4pro / v4flash / v4air 三档，本轮为继续训练。",
        "",
        "### 本轮改动",
        "- 数据：v5mix，47420 行 / 7.38M token；身份样本 18000（其中约 8 成为无 system，专治无 system 自称通义千问）",
        "- 工具结果改用 tools.py 真实 JSON 结构（此前用自然语言伪造，与软件不一致）",
        "- 通用语料剔除 3201 条小说/剧本式样本，抑制「图书管理员」式角色扮演串味",
        "- 超参：LR 3e-5 → 8e-5，cosine + warmup 200 + min_lr_ratio 0.05（上一轮学习停滞）",
        "- 从上一轮三档权重热启动，秩保持 64 / 32 / 16",
        "",
        f"- 数据统计：{json.dumps(stats, ensure_ascii=False)}",
        "",
        "### 三档产物",
        "```json",
        json.dumps(entries, ensure_ascii=False, indent=1),
        "```",
    ])

    rel = get_or_create_release(body)
    if not rel:
        return 2

    manifest = os.path.join(LOGS, "v5-MANIFEST.json")
    with io.open(manifest, "w", encoding="utf-8") as f:
        json.dump({"tag": TAG, "tiers": entries,
                   "assets": [{"name": n, "bytes": os.path.getsize(p)} for p, n in items if os.path.isfile(p)]},
                  f, ensure_ascii=False, indent=2)
    items.append((manifest, "v5-MANIFEST.json"))

    ok = 0
    for p, n in items:
        if not os.path.isfile(p):
            continue
        if upload(rel, p, n):
            ok += 1
    log(f"=== finished {ok}/{len(items)} ===")
    with io.open(os.path.join(LOGS, "upload_v5_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": TAG, "ok": ok, "total": len(items), "tiers": entries,
                   "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
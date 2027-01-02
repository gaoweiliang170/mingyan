# -*- coding: utf-8 -*-
"""Upload the self-built foundation S1 artifacts as a GitHub Release."""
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
BASE = r"F:\mingyan\foundation"
LOGS = r"F:\mingyan\logs"
TAG = "v1.2-s1-foundation"
REL_NAME = "铭言自研底座 S1 预训练产物（MingYan Foundation S1）"


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with io.open(os.path.join(LOGS, "upload_s1.log"), "a", encoding="utf-8") as f:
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


def read_json(p):
    try:
        return json.load(io.open(p, encoding="utf-8"))
    except Exception:
        return {}


def get_or_create_release(body):
    r = requests.get(f"{API}/releases", headers=H, timeout=30)
    if r.status_code == 200:
        for it in r.json():
            if it.get("tag_name") == TAG:
                log(f"release already exists id={it['id']}")
                return it
    repo = requests.get(API, headers=H, timeout=30).json()
    target = repo.get("default_branch", "main")
    payload = {"tag_name": TAG, "name": REL_NAME, "body": body,
               "target_commitish": target, "draft": False, "prerelease": False}
    r = requests.post(f"{API}/releases", headers=H, json=payload, timeout=120)
    if r.status_code not in (200, 201):
        log(f"create release FAILED {r.status_code}: {(r.text or '')[:300]}")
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
        log(f"asset exists, skip {name}")
        return True
    size = os.path.getsize(path)
    log(f"uploading {name} ({size/1048576:.2f} MiB)")
    t0 = time.time()
    try:
        with open(path, "rb") as f:
            r = requests.post(f"{UP}/releases/{rel['id']}/assets?name={name}",
                              headers={**H, "Content-Type": "application/octet-stream"},
                              data=f, timeout=7200)
    except Exception as e:
        log(f"upload EXC {name}: {type(e).__name__} {e}")
        return False
    if r.status_code in (200, 201):
        log(f"ok {name} in {time.time()-t0:.1f}s")
        return True
    log(f"FAIL {name} {r.status_code} {(r.text or '')[:300]}")
    return False


def main():
    rep = read_json(os.path.join(BASE, r"runs\s1\train_report.json"))
    smoke = read_json(os.path.join(BASE, r"runs\smoke\smoke_report.json"))
    tok_eval = read_json(os.path.join(BASE, r"runs\tokenizer\eval_report.json"))
    bpe = read_json(os.path.join(BASE, r"data\train_bpe_report.json"))
    log(f"s1 report: {json.dumps(rep, ensure_ascii=False)[:600]}")

    final = os.path.join(BASE, r"runs\s1\final.pt")
    sha = sha256(final) if os.path.isfile(final) else ""

    body = "\n".join([
        "## 铭言自研底座 · 阶段 2（S1 预训练）",
        "",
        "从零实现并训练的 decoder-only 小模型，不是 Qwen 的适配器。",
        "",
        f"- 参数量：总 25.17M / 非嵌入 12.59M",
        f"- 训练：6000 步，seq=512，batch=32，lr=1e-3，warmup=200",
        f"- 最终 loss：{rep.get('final_loss', 'n/a')}，吞吐 {rep.get('tok_per_s', 'n/a')} tok/s",
        f"- 分词器：自研 BPE，词表 32768，中文 1.851 汉字/token，英文 3.796 字符/token，验收 PASS",
        f"- 冒烟测试：400 步 loss 由 8.9649 降至 0.0005，贪心预测 8/8，verdict PASS",
        f"- final.pt SHA256：{sha}",
        f"- final.pt 大小：{os.path.getsize(final) if os.path.isfile(final) else 0} 字节",
        "",
        "### 资产清单",
        "- s1-final.pt：S1 模型权重",
        "- s1-tokenizer.json / s1-vocab.json：自研 BPE 分词器",
        "- s1-train_report.json / s1-run.log / s1-train.log：训练报告与日志",
        "- s1-tokenizer-eval_report.json / s1-train_bpe_report.json：分词器验收",
        "- s1-smoke_report.json：架构冒烟报告",
        "",
        "### 指标快照",
        "```json",
        json.dumps({"train": rep, "tokenizer_eval": tok_eval, "bpe": bpe, "smoke": smoke},
                   ensure_ascii=False, indent=1)[:2500],
        "```",
    ])

    rel = get_or_create_release(body)
    if not rel:
        return 2

    items = [
        (final, "s1-final.pt"),
        (os.path.join(BASE, r"tokenizer\tokenizer.json"), "s1-tokenizer.json"),
        (os.path.join(BASE, r"tokenizer\vocab.json"), "s1-vocab.json"),
        (os.path.join(BASE, r"runs\s1\train_report.json"), "s1-train_report.json"),
        (os.path.join(BASE, r"runs\s1\run.log"), "s1-run.log"),
        (os.path.join(BASE, r"runs\s1\train.log"), "s1-train.log"),
        (os.path.join(BASE, r"runs\tokenizer\eval_report.json"), "s1-tokenizer-eval_report.json"),
        (os.path.join(BASE, r"data\train_bpe_report.json"), "s1-train_bpe_report.json"),
        (os.path.join(BASE, r"runs\smoke\smoke_report.json"), "s1-smoke_report.json"),
    ]
    ok = 0
    for p, n in items:
        if not os.path.isfile(p):
            log(f"missing, skip {p}")
            continue
        if upload(rel, p, n):
            ok += 1
    log(f"=== done {ok}/{len(items)} | {API.replace('/api.github.com/repos','https://github.com')}/releases/tag/{TAG} ===")
    with io.open(os.path.join(LOGS, "upload_s1_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": TAG, "release_id": rel["id"], "assets_ok": ok, "total": len(items),
                   "sha256_final": sha}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    sys.exit(main())
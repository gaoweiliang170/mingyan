# -*- coding: utf-8 -*-
"""Upload this round's code/doc changes to GitHub via Contents API.

Usage:
    python upload_code.py --dry-run     # list only
    python upload_code.py               # actually push

Safety:
    * whitelist based: only source / scripts / docs are considered
    * skips anything > 2 MiB, any model weights, caches, datasets, screenshots
    * never uploads tokens or backend.json
"""
import base64
import io
import json
import os
import re
import sys
import time

import requests

TOK = os.environ.get("GH_TOKEN", "")
if not TOK:
    try:
        TOK = io.open(r"F:\mingyan\.gh_token", encoding="utf-8").read().strip()
    except Exception:
        TOK = ""
if not TOK:
    print("FATAL: GH_TOKEN missing")
    sys.exit(2)

OWNER, REPO = "gaoweiliang170", "mingyan"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"
H = {"Authorization": "token " + TOK, "User-Agent": "marvis-mingyan",
     "Accept": "application/vnd.github+json"}
BASE = r"F:\mingyan"
LOG = os.path.join(BASE, "logs", "upload_code.log")
MAX_BYTES = 2 << 20
TEXT_EXT = {".py", ".ps1", ".md", ".json", ".html", ".css", ".js", ".txt", ".bat", ".cfg", ".toml", ".yaml", ".yml"}
SKIP_NAME = {"backend.json", "gh_token.txt", ".git-credentials"}
# 构建产物 / 自动重命名备份 / 冻结工具输出，一律不回传
EXCLUDE_DIR = {"build", "dist", "__pycache__", "_ms_cache", "node_modules", ".git", "shots", "env"}
EXCLUDE_NAME = re.compile(r"(_\d{8}_\d{6}(_\d{2,3})?|_backup|^xref-|^warn-|^base_library|\.spec$)", re.I)

DRY = "--dry-run" in sys.argv


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    try:
        with io.open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def collect():
    """local path -> repo path"""
    m = {}

    def add_dir(local_dir, repo_dir, recursive=False, exts=None, prefix_filter=None):
        if not os.path.isdir(local_dir):
            return
        walk = os.walk(local_dir) if recursive else [(local_dir, [], os.listdir(local_dir))]
        for root, _dirs, files in walk:
            for fn in files:
                p = os.path.join(root, fn)
                if not os.path.isfile(p):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                if ext not in (exts or TEXT_EXT):
                    continue
                if fn in SKIP_NAME:
                    continue
                if EXCLUDE_NAME.search(fn):
                    continue
                if prefix_filter and not fn.startswith(prefix_filter):
                    continue
                if os.path.getsize(p) > MAX_BYTES:
                    continue
                rel = os.path.relpath(p, local_dir).replace("\\", "/")
                if any(part in EXCLUDE_DIR for part in rel.split("/")[:-1]):
                    continue
                m[p] = (repo_dir + "/" + rel).replace("//", "/")

    # client software
    add_dir(os.path.join(BASE, "app"), "src/client", recursive=True)
    # desktop exe launcher
    add_dir(os.path.join(BASE, "desktop"), "src/desktop", recursive=True)
    # self-built foundation
    add_dir(os.path.join(BASE, "foundation"), "src/foundation", recursive=True)
    # tools
    add_dir(os.path.join(BASE, "tools"), "src/tools", recursive=True)
    # training scripts at root
    for fn in ["train_v4tier.py", "train_mingyan_v10_ddp.py", "train_mingyan_v9_20261231_002522_448.py",
               "tiers_worker.ps1", "tiers_worker_v5.ps1", "pipeline_tiers.ps1", "pipeline_v5.ps1",
               "pipeline_v13.ps1", "pipeline_v14.ps1", "launch_v5_gpu.ps1", "launch_v5_after_s1.ps1",
               "tiers_verify.ps1", "tiers_promote.ps1", "start_ddp_full.ps1", "watch_infer.ps1"]:
        p = os.path.join(BASE, fn)
        if os.path.isfile(p) and os.path.getsize(p) <= MAX_BYTES:
            m[p] = "src/train/" + fn
    # stats json
    for fn in ["v5mix_stats.json", "v4mix_stats.json"]:
        p = os.path.join(BASE, "data", fn)
        if os.path.isfile(p) and os.path.getsize(p) <= MAX_BYTES:
            m[p] = "data/" + fn
    return m


def put(path, data, message):
    url = f"{API}/contents/{path}"
    payload = {"message": message,
               "content": base64.b64encode(data).decode("ascii"),
               "branch": "main"}
    try:
        r = requests.get(url, headers=H, params={"ref": "main"}, timeout=25)
        if r.status_code == 200:
            payload["sha"] = r.json()["sha"]
    except Exception as e:
        log(f"  GET fail {path}: {type(e).__name__}")
        return False
    for attempt in range(3):
        try:
            r = requests.put(url, headers=H, json=payload, timeout=60)
            if r.status_code in (200, 201):
                return True
            if r.status_code in (409, 422) and attempt == 0:
                time.sleep(2)
                continue
            log(f"  PUT fail {path} {r.status_code} {(r.text or '')[:160]}")
            return False
        except Exception as e:
            log(f"  PUT exc {path} {type(e).__name__}")
            time.sleep(2)
    return False


def main():
    files = collect()
    log(f"=== collected {len(files)} files (dry_run={DRY}) ===")
    ok = fail = 0
    for local, repo in sorted(files.items(), key=lambda x: x[1]):
        size = os.path.getsize(local)
        if DRY:
            print(f"  {repo:52s} {size:8d}  <- {local}")
            continue
        try:
            data = io.open(local, "rb").read()
        except Exception as e:
            log(f"  read fail {local}: {e}")
            fail += 1
            continue
        if put(repo, data, f"sync {repo} ({time.strftime('%Y-%m-%d %H:%M')})"):
            ok += 1
            log(f"  ok {repo} ({size} B)")
        else:
            fail += 1
    if DRY:
        print(f"total={len(files)}")
        return 0
    log(f"=== upload finished ok={ok} fail={fail} ===")
    with io.open(os.path.join(BASE, "logs", "upload_code_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"ok": ok, "fail": fail, "total": len(files),
                   "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
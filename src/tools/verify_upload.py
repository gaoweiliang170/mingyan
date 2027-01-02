# -*- coding: utf-8 -*-
"""Verify what actually landed in the repo after upload."""
import io
import os

import requests

TOK = (os.environ.get("GH_TOKEN") or
       io.open(r"F:\mingyan\.gh_token", encoding="utf-8").read().strip())
H = {"Authorization": "token " + TOK, "User-Agent": "marvis-mingyan",
     "Accept": "application/vnd.github+json"}
API = "https://api.github.com/repos/gaoweiliang170/mingyan"


def ls(path=""):
    try:
        r = requests.get(f"{API}/contents/{path}", headers=H, timeout=20)
        return r.json() if r.status_code == 200 else []
    except Exception:
        return []


for top in ["src/client", "src/desktop", "src/train", "src/foundation", "data"]:
    items = ls(top)
    names = [i["name"] for i in items if isinstance(i, dict)]
    print(f"[{top}] n={len(names)}")
    for n in sorted(names)[:40]:
        print("   ", n)

# 敏感文件必须不存在
print("\n=== sensitive check ===")
for suspect in [".gh_token", "backend.json", "src/client/backend.json", "src/tools/backend.json"]:
    r = requests.get(f"{API}/contents/{suspect}", headers=H, timeout=20)
    print(f"{suspect}: {'PRESENT !!' if r.status_code == 200 else 'absent (ok)'}")

# 最近提交
print("\n=== recent commits ===")
r = requests.get(f"{API}/commits", headers=H, params={"per_page": 5}, timeout=20)
if r.status_code == 200:
    for c in r.json():
        print(c["commit"]["message"].split("\n")[0][:80], "|", c["commit"]["author"]["date"])
print("\nrepo_size_kb=", (requests.get(API, headers=H, timeout=20).json() or {}).get("size"))
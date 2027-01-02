# -*- coding: utf-8 -*-
"""Verify GitHub credential and repo writability."""
import os
import sys

import requests

TOK = os.environ.get("GH_TOKEN", "")
if not TOK:
    print("NO TOKEN")
    sys.exit(2)

H = {"Authorization": "token " + TOK, "User-Agent": "marvis-mingyan",
     "Accept": "application/vnd.github+json"}
OWNER, REPO = "gaoweiliang170", "mingyan"


def show(tag, url):
    try:
        r = requests.get(url, headers=H, timeout=20)
        print(tag, r.status_code, end=" | ")
        if r.status_code == 200:
            return r.json()
        print((r.text or "")[:160])
        return None
    except Exception as e:
        print(tag, "EXC", type(e).__name__, str(e)[:120])
        return None


u = show("user", "https://api.github.com/user")
if u:
    print("login=", u.get("login"))

rl = show("rate", "https://api.github.com/rate_limit")
if rl:
    core = rl.get("resources", {}).get("rate", {})
    print("remaining=", core.get("remaining"), "limit=", core.get("limit"))

repo = show("repo", f"https://api.github.com/repos/{OWNER}/{REPO}")
if repo:
    print("default_branch=", repo.get("default_branch"), "size_kb=", repo.get("size"),
          "private=", repo.get("private"), "perms_push=", (repo.get("permissions") or {}).get("push"))

# 仓库现有顶层结构，避免重复上传
try:
    c = requests.get(f"https://api.github.com/repos/{OWNER}/{REPO}/contents/", headers=H, timeout=20)
    if c.status_code == 200:
        print("top_level=", sorted(i["name"] for i in c.json()))
    else:
        print("top_level unavailable", c.status_code)
except Exception as e:
    print("top_level EXC", type(e).__name__)
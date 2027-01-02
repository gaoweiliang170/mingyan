# -*- coding: utf-8 -*-
"""List existing repo tree (2 levels) so uploads do not collide."""
import os

import requests

TOK = os.environ["GH_TOKEN"]
H = {"Authorization": "token " + TOK, "User-Agent": "marvis-mingyan",
     "Accept": "application/vnd.github+json"}
API = "https://api.github.com/repos/gaoweiliang170/mingyan"


def ls(path=""):
    try:
        r = requests.get(f"{API}/contents/{path}", headers=H, timeout=20)
        if r.status_code != 200:
            return []
        return r.json()
    except Exception as e:
        print("EXC", path, type(e).__name__)
        return []


for top in ["", "src", "adapters", "logs", "data", "index", "model_configs"]:
    items = ls(top)
    if not items:
        print(f"[{top or '/'}] (empty or unavailable)")
        continue
    print(f"[{top or '/'}] " + ", ".join(
        f"{i['name']}{'/' if i['type']=='dir' else ''}" for i in items))

for top in ["src", "adapters"]:
    for i in ls(top):
        if i["type"] == "dir":
            sub = ls(f"{top}/{i['name']}")
            print(f"  [{top}/{i['name']}] " + ", ".join(x["name"] for x in sub[:20]))
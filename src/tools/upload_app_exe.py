# -*- coding: utf-8 -*-
"""Upload the desktop client executable as its own Release."""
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
TAG = "v1.2-app-desktop"
REL_NAME = "铭言 MingYan 桌面客户端（Windows，三底座 + 深色模式 + GPU 监测）"


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with io.open(os.path.join(LOGS, "upload_app.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_or_create(body):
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
        if rr.status_code == 200 and name in {a["name"] for a in rr.json()}:
            log(f"skip existing {name}")
            return True
    except Exception:
        pass
    size = os.path.getsize(path)
    log(f"uploading {name} ({size/1048576:.2f} MiB)")
    t0 = time.time()
    try:
        with open(path, "rb") as f:
            r = requests.post(f"{UP}/releases/{rel['id']}/assets?name={name}",
                              headers={**H, "Content-Type": "application/octet-stream"},
                              data=f, timeout=3600)
    except Exception as e:
        log(f"EXC {name}: {type(e).__name__} {e}")
        return False
    if r.status_code in (200, 201):
        log(f"ok {name} {time.time()-t0:.0f}s")
        return True
    log(f"FAIL {name} {r.status_code} {(r.text or '')[:200]}")
    return False


def main():
    exe = os.path.join(BASE, r"desktop\dist\MingYan.exe")
    if not os.path.isfile(exe):
        log("MingYan.exe missing")
        return 2
    size = os.path.getsize(exe)
    sha = sha256(exe)
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(exe)))

    body = "\n".join([
        "## 铭言 MingYan 桌面客户端",
        "",
        "pywebview + WebView2 打包的单文件窗口程序，Windows 下双击即用。",
        "",
        f"- MingYan.exe：{size} 字节（{size/1048576:.1f} MiB），构建于 {mtime}",
        f"- SHA256：{sha}",
        "- 依赖：WebView2 Runtime（Win10/11 通常已预装）",
        "",
        "### 功能",
        "- 三底座切换：千问底座（本地三档 pro/flash/air）、DeepSeek 底座（本地权重）、ChatGPT 底座（本地开源替代）",
        "- 深色 / 浅色主题，记忆上次选择",
        "- 侧边栏实时 GPU 监测：每卡利用率、显存、功率、温度",
        "- 8 个本地工具闭环：read_file / write_file / list_dir / run_shell / web_search / screenshot / mouse_click / keyboard_type",
        "- 风险分级：只读工具直接执行，写文件 / 执行命令 / 键鼠操作需前端二次确认",
        "",
        "### 说明",
        "模型与后端不打包进 exe，仍从本机 F 盘加载；exe 只负责拉起后端并显示界面。",
        "源码见仓库 src/client 与 src/desktop。",
    ])

    rel = get_or_create(body)
    if not rel:
        return 2

    items = [(exe, "MingYan.exe")]
    icon = os.path.join(BASE, r"desktop\assets\mingyan.png")
    if os.path.isfile(icon):
        items.append((icon, "mingyan.png"))
    for fn in ["启动铭言客户端.bat"]:
        p = os.path.join(BASE, "app", fn)
        if os.path.isfile(p):
            items.append((p, fn))

    ok = 0
    for p, n in items:
        if upload(rel, p, n):
            ok += 1
    log(f"=== done {ok}/{len(items)} ===")
    with io.open(os.path.join(LOGS, "upload_app_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": TAG, "ok": ok, "total": len(items), "exe_bytes": size,
                   "sha256": sha}, f, ensure_ascii=False, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
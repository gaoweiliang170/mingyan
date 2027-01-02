# -*- coding: utf-8 -*-
"""Download local base models (DeepSeek / ChatGPT-open substitute) from ModelScope.

No API key needed. Writes into F:\\mingyan\\models\\<name>. Logs to stdout.
Usage:  python dl_bases.py <name1> [name2 ...]      # or 'all'
"""
import os, sys, time, traceback

os.environ.setdefault("MODELSCOPE_CACHE", r"F:\mingyan\models\_ms_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from modelscope.hub.snapshot_download import snapshot_download

ROOT = r"F:\mingyan\models"

# logical name -> (modelscope model id, local dir name)
PLAN = {
    "deepseek15": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-1.5B"),
    "deepseek7":  ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",   "DeepSeek-R1-Distill-Qwen-7B"),
    "glm4":       ("ZhipuAI/glm-4-9b-chat",                    "GLM-4-9B-Chat"),
    "qwen7":      ("Qwen/Qwen2.5-7B-Instruct",                 "Qwen2.5-7B-Instruct"),
}


def size_of(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                t += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return t


def fetch(key):
    mid, dirname = PLAN[key]
    out = os.path.join(ROOT, dirname)
    print(f"[{time.strftime('%H:%M:%S')}] START {key} <- {mid}", flush=True)
    t0 = time.time()
    try:
        path = snapshot_download(mid, local_dir=out)
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] FAIL  {key}: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return False
    dt = time.time() - t0
    gb = size_of(path) / (1 << 30)
    print(f"[{time.strftime('%H:%M:%S')}] DONE  {key} -> {path}  {gb:.2f} GB in {dt/60:.1f} min "
          f"({gb*1024/max(dt,1):.2f} MB/s)", flush=True)
    return True


if __name__ == "__main__":
    args = sys.argv[1:] or ["deepseek15"]
    if args == ["all"]:
        args = ["deepseek15", "glm4", "deepseek7"]
    ok, bad = [], []
    for k in args:
        (ok if fetch(k) else bad).append(k)
    print(f"[{time.strftime('%H:%M:%S')}] SUMMARY ok={ok} failed={bad}", flush=True)
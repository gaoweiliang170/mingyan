# -*- coding: utf-8 -*-
"""Probe real download bandwidth for candidate base models."""
import os, time, sys, requests

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

CANDIDATES = [
    ("hf-mirror", "https://hf-mirror.com/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/resolve/main/config.json"),
    ("hf-mirror", "https://hf-mirror.com/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/resolve/main/model-00001-of-000002.safetensors"),
    ("modelscope", "https://www.modelscope.cn/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/resolve/master/config.json"),
]


def probe(tag, url, seconds=8.0):
    try:
        r = requests.get(url, stream=True, timeout=20, allow_redirects=True)
        if r.status_code != 200:
            print(f"{tag} {url[:80]} -> HTTP {r.status_code}")
            return None
        buf = bytearray()
        t0 = time.time()
        for chunk in r.iter_content(chunk_size=1 << 20):
            buf.extend(chunk)
            if time.time() - t0 >= seconds or len(buf) >= (200 << 20):
                break
        r.close()
        dt = max(time.time() - t0, 1e-6)
        mb = len(buf) / (1 << 20)
        sp = mb / dt
        print(f"{tag:11s} {mb:8.1f} MB / {dt:5.1f}s = {sp:7.2f} MB/s   <- {url.split('/')[-1][:44]}")
        return sp
    except Exception as e:
        print(f"{tag} {url[:80]} -> FAIL {type(e).__name__}: {e}")
        return None


if __name__ == "__main__":
    print("=== probe start ===")
    for tag, url in CANDIDATES:
        probe(tag, url)
    print("=== probe done ===")
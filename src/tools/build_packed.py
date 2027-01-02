# -*- coding: utf-8 -*-
"""构建 packed 训练缓存

读 jsonl（messages 格式）→ chat template → tokenize → 拼接 → 按 MAXLEN 切块
输出 int32 数组 npy，供 train_mingyan_v10_ddp.py 的 PackedDS 直接 np.load

用法：
  python build_packed.py <jsonl> <out.npy> [maxlen]
"""
import io
import json
import os
import sys
import time

os.environ["HF_HOME"] = r"F:\env\hf"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
from transformers import AutoTokenizer

BASE = r"F:\mingyan\Qwen3-4B-Instruct-2507"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else r"F:\mingyan\data\mingyan_train_v12.jsonl"
    dst = sys.argv[2] if len(sys.argv) > 2 else r"F:\mingyan\cache\v12_packed_1536.npy"
    maxlen = int(sys.argv[3]) if len(sys.argv) > 3 else 1536

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    eos = tok.eos_token_id or 151645

    buf = []
    rows = 0
    bad = 0
    with io.open(src, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception:
                bad += 1
                continue
            msgs = s.get("messages") or []
            if not msgs:
                continue
            try:
                text = tok.apply_chat_template(msgs, tokenize=False)
            except Exception:
                bad += 1
                continue
            ids = tok(text, add_special_tokens=False)["input_ids"]
            buf.extend(ids)
            buf.append(eos)
            rows += 1
            if rows % 5000 == 0:
                print(f"  tokenized {rows} rows, tokens={len(buf)}, {time.time()-t0:.0f}s", flush=True)

    n = len(buf) // maxlen
    arr = np.array(buf[:n * maxlen], dtype=np.int32).reshape(n, maxlen)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst, arr)
    print(json.dumps({
        "src": src, "dst": dst, "rows": rows, "bad": bad,
        "tokens": len(buf), "packed": int(n), "maxlen": maxlen,
        "bytes": os.path.getsize(dst), "seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
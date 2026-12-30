import os, json, re, glob
import numpy as np, torch
from transformers import AutoTokenizer, AutoModel

DOCS = "/root/mingyan/docs"
OUT  = "/root/mingyan/index"
EMB  = "/root/mingyan/models/bge"
os.makedirs(OUT, exist_ok=True)

def split(text):
    """按 Markdown 二级小节切，保证一个事实（价格/配置/时长）不被切断"""
    parts = re.split(r"\n(?=## )", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p: continue
        body = "\n".join(l for l in p.split("\n") if not l.startswith("# "))
        body = body.strip()
        if len(body) > 400:  # 过长小节再按条目切
            buf = ""
            for line in body.split("\n"):
                if len(buf) + len(line) <= 350:
                    buf += line + "\n"
                else:
                    if buf.strip(): out.append(buf.strip())
                    buf = line + "\n"
            if buf.strip(): out.append(buf.strip())
        elif len(body) > 12:
            out.append(body)
    return out

chunks = []
for f in sorted(glob.glob(os.path.join(DOCS, "*.md"))):
    title = os.path.basename(f)
    for i, c in enumerate(split(open(f, encoding="utf-8").read())):
        chunks.append({"id": f"{title}#{i}", "file": title, "text": c})
print("切片数", len(chunks))

tok = AutoTokenizer.from_pretrained(EMB)
mod = AutoModel.from_pretrained(EMB).to("cuda").eval()

def enc(texts, bs=16):
    vecs = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i+bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad():
            v = mod(**b).last_hidden_state[:, 0]
        vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
    return np.vstack(vecs)

vec = enc([c["text"] for c in chunks]).astype(np.float32)
np.save(os.path.join(OUT, "vec.npy"), vec)
json.dump(chunks, open(os.path.join(OUT, "chunks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("索引完成", vec.shape)

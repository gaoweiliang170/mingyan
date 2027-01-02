# -*- coding: utf-8 -*-
"""铭言自研底座 · 阶段1 分词器训练

按 docs/02-tokenizer.md 实现：
  - byte-level BPE，词表 32768（含 16 个特殊 token，id 0-15）
  - 预切分：中文单字 / 英文整词 / 数字 3 位 / 空白 独立成段
  - 语料：现有对话语料 + 英文数学 + 代码与结构化文本，单文档截 32K 字符
  - 产物：foundation/tokenizer/tokenizer.json、vocab.json、merges.txt

用法：
  python train_bpe.py [vocab_size] [max_mb]
"""
import glob
import io
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HOME", r"F:\env\hf")
os.environ.setdefault("TMP", r"F:\env\temp")
os.environ.setdefault("TEMP", r"F:\env\temp")

ROOT = r"F:\mingyan\foundation"
DATA = os.path.join(ROOT, "data")
OUTDIR = os.path.join(ROOT, "tokenizer")
CORPUS = os.path.join(DATA, "corpus_raw.txt")
STATS = os.path.join(DATA, "corpus_stats.json")

SPECIALS = [
    "<pad>", "<bos>", "<eos>",
    "<tool>", "</tool>",
    "<think>", "</think>",
    "<tool_result>", "</tool_result>",
    "<system>", "</system>",
    "<user>", "</user>",
    "<assistant>", "</assistant>",
    "<|endoftext|>",
]

# 语料来源：对话 jsonl（中文为主）+ 英文数学 + 代码
JSONL_SOURCES = [
    (r"F:\mingyan\data\mingyan_train_v4mix.jsonl", 1.0),
    (r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl", 0.6),
]
CODE_GLOBS = [
    (r"F:\mingyan\foundation\**\*.py", 3),
    (r"F:\mingyan\foundation\**\*.md", 3),
    (r"F:\mingyan\tools\*.py", 2),
    (r"F:\mingyan\app\*.py", 2),
    (r"F:\mingyan\*.py", 2),
]
DOC_GLOBS = [
    (r"F:\mingyan\docs\*.md", 1),
    (r"F:\mingyan\*.md", 1),
]

DOC_CHAR_CAP = 32000


def w_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl_texts(path, ratio=1.0, rng=None):
    """从对话 jsonl 抽取纯文本，按比例抽样"""
    rng = rng or random.Random(20270101)
    out = []
    if not os.path.exists(path):
        return out
    with io.open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ratio < 1.0 and rng.random() > ratio:
                continue
            try:
                s = json.loads(line)
            except Exception:
                continue
            parts = []
            for m in (s.get("messages") or []):
                c = m.get("content")
                if c:
                    parts.append(str(c)[:DOC_CHAR_CAP])
            if parts:
                out.append("\n".join(parts)[:DOC_CHAR_CAP])
    return out


def read_code(patterns):
    out = []
    for pat, _w in patterns:
        for p in glob.glob(pat, recursive=True):
            try:
                if os.path.getsize(p) > 2 * 1024 * 1024:
                    continue
                with io.open(p, "r", encoding="utf-8", errors="replace") as f:
                    t = f.read(DOC_CHAR_CAP)
                if t.strip():
                    out.append(t)
            except Exception:
                continue
    return out


def build_corpus(max_mb=220):
    rng = random.Random(20270101)
    docs = []
    src_stats = {}
    for path, ratio in JSONL_SOURCES:
        d = read_jsonl_texts(path, ratio, rng)
        src_stats[os.path.basename(path)] = len(d)
        docs.extend(d)
    code = read_code(CODE_GLOBS)
    src_stats["code"] = len(code)
    docs.extend(code * 3)
    md = read_code(DOC_GLOBS)
    src_stats["docs"] = len(md)
    docs.extend(md)

    rng.shuffle(docs)
    limit = int(max_mb * 1024 * 1024)
    written = 0
    n = 0
    os.makedirs(DATA, exist_ok=True)
    with io.open(CORPUS, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            b = d.encode("utf-8")
            if written + len(b) > limit:
                break
            f.write(d + "\n")
            written += len(b)
            n += 1
    stats = {"docs_used": n, "bytes": written, "mb": round(written / 1024 / 1024, 1),
             "sources": src_stats, "corpus": CORPUS}
    w_json(STATS, stats)
    return stats


def train(vocab_size=32768):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

    os.makedirs(OUTDIR, exist_ok=True)
    tok = Tokenizer(models.BPE())
    # 预切分：空白 / 中文单字 / 英文整词 / 数字三位 / 其他符号串
    split_re = r"\s+|[一-龥]|[A-Za-z]+|\d{1,3}|[^\sA-Za-z0-9一-龥]+"
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(split_re, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
        min_frequency=2,
    )
    t0 = time.time()
    tok.train([CORPUS], trainer)
    sec = round(time.time() - t0, 1)

    tj = os.path.join(OUTDIR, "tokenizer.json")
    tok.save(tj)
    os.makedirs(os.path.join(OUTDIR, "hf"), exist_ok=True)
    tok.save(os.path.join(OUTDIR, "hf", "tokenizer.json"))
    vocab = tok.get_vocab()
    with io.open(os.path.join(OUTDIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sorted(vocab.items(), key=lambda kv: kv[1])), f, ensure_ascii=False)
    return {"tokenizer_json": tj, "vocab_size": tok.get_vocab_size(), "train_seconds": sec}


def main():
    vocab_size = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
    max_mb = int(sys.argv[2]) if len(sys.argv) > 2 else 220
    print("[1/2] 构建语料 ...", flush=True)
    st = build_corpus(max_mb)
    print(json.dumps(st, ensure_ascii=False), flush=True)
    print("[2/2] 训练 BPE ...", flush=True)
    rep = train(vocab_size)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    w_json(os.path.join(DATA, "train_bpe_report.json"), {"corpus": st, "train": rep})


if __name__ == "__main__":
    main()
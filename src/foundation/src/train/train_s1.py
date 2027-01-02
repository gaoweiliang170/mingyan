# -*- coding: utf-8 -*-
"""铭言自研底座 · 阶段2 S1 正式预训练

流程：
  1) 用自研 BPE 分词器把 foundation\\data\\corpus_raw.txt 打成 token 流缓存
     foundation\\data\\<preset>_tokens.bin（uint16）+ .meta.json
  2) 随机窗口采样训练，AdamW + warmup + cosine，fp16（CUDA 可用时）
  3) checkpoint 落 foundation\\runs\\<preset>\\ckpt-N.pt，最终 final.pt + train_report.json

示例：
  python -m src.train.train_s1 --preset S1 --device cuda --steps 6000 --batch 16 --seq 512 --lr 6e-4
  python -m src.train.train_s1 --pack-only
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # F:\mingyan\foundation
sys.path.insert(0, ROOT)

from src.config import get_config                          # noqa: E402
from src.model.mingyan_lm import MingYanLM                 # noqa: E402

CORPUS = os.path.join(ROOT, "data", "corpus_raw.txt")
TOK_JSON = os.path.join(ROOT, "tokenizer", "tokenizer.json")


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)


def pack_tokens(preset, force=False, limit_mb=0):
    """把语料编码为 uint16 token 流，缓存复用。"""
    tag = preset.lower()
    bin_path = os.path.join(ROOT, "data", "%s_tokens.bin" % tag)
    meta_path = os.path.join(ROOT, "data", "%s_tokens.meta.json" % tag)
    src_mtime = os.path.getmtime(CORPUS)
    if not force and os.path.exists(bin_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        if abs(meta.get("corpus_mtime", 0) - src_mtime) < 1 and meta.get("n_tokens", 0) > 0:
            log("复用 token 缓存：%s  n_tokens=%d" % (bin_path, meta["n_tokens"]))
            return bin_path, meta["n_tokens"]

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK_JSON)
    t0 = time.time()
    total = 0
    chunks = []
    cap = limit_mb * 1024 * 1024 if limit_mb else 0
    with open(CORPUS, "r", encoding="utf-8", errors="ignore") as f:
        buf = []
        buf_len = 0
        read = 0
        for line in f:
            buf.append(line)
            buf_len += len(line)
            read += len(line)
            if buf_len >= 1_000_000:
                ids = tok.encode("".join(buf), add_special_tokens=False).ids
                chunks.append(np.asarray(ids, dtype=np.uint16))
                total += len(ids)
                buf, buf_len = [], 0
                if cap and read >= cap:
                    break
        if buf:
            ids = tok.encode("".join(buf), add_special_tokens=False).ids
            chunks.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    arr.tofile(bin_path)
    meta = {"n_tokens": int(arr.size), "corpus": CORPUS, "corpus_mtime": src_mtime,
            "tokenizer": TOK_JSON, "dtype": "uint16", "bytes": int(arr.size * 2),
            "pack_seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("打包完成：%s  n_tokens=%d  bytes=%d  %.1fs" % (bin_path, arr.size, arr.size * 2, time.time() - t0))
    return bin_path, int(arr.size)


def sample_batch(data, batch, seq, rng, device):
    n = data.size
    ix = rng.integers(0, n - seq - 1, size=batch)
    xb = np.empty((batch, seq), dtype=np.int64)
    yb = np.empty((batch, seq), dtype=np.int64)
    for j, i in enumerate(ix):
        xb[j] = data[i:i + seq]
        yb[j] = data[i + 1:i + 1 + seq]
    return (torch.from_numpy(xb).to(device, non_blocking=True),
            torch.from_numpy(yb).to(device, non_blocking=True))


def lr_at(step, total, base_lr, warmup, min_ratio=0.1):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    p = min(1.0, max(0.0, p))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="S1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "s1"))
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--force-pack", action="store_true")
    ap.add_argument("--limit-mb", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = get_config(args.preset)
    args.seq = min(args.seq, cfg.max_seq_len)
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train.log"), "a", encoding="utf-8")

    def log2(msg):
        log(msg)
        logf.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))
        logf.flush()

    bin_path, n_tokens = pack_tokens(args.preset, force=args.force_pack, limit_mb=args.limit_mb)
    if args.pack_only:
        return 0

    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    if data.size < args.seq * 4:
        log2("语料过短，无法训练：n_tokens=%d" % data.size)
        return 2

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model = MingYanLM(cfg).to(device)
    n_param = model.num_params()
    log2("preset=%s params=%.2fM (non-emb %.2fM) device=%s seq=%d batch=%d"
         % (args.preset, n_param / 1e6, model.num_params(non_embedding=True) / 1e6,
            device, args.seq, args.batch))
    log2("语料 tokens=%d (%.1fM)" % (n_tokens, n_tokens / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.weight_decay)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    step0 = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                log2("优化器状态恢复失败（忽略）：%s" % e)
        step0 = int(ck.get("step", 0))
        log2("从 %s 恢复，step=%d" % (args.resume, step0))

    rng = np.random.default_rng(args.seed + step0)
    t0 = time.time()
    losses = []
    last_time_check = t0
    tok_done = 0
    step = step0
    interrupted = False

    def save(tag_step, final=False):
        path = os.path.join(args.out, "final.pt" if final else "ckpt-%d.pt" % tag_step)
        payload = {
            "model": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(),
            "step": tag_step,
            "cfg": cfg.to_dict(),
            "preset": args.preset,
            "tokens": n_tokens,
            "args": vars(args),
        }
        torch.save(payload, path)
        log2("已保存 %s" % path)
        return path

    model.train()
    try:
        while step < args.steps:
            lr = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = lr
            xb, yb = sample_batch(data, args.batch, args.seq, rng, device)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(xb, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                _, loss = model(xb, yb)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            step += 1
            tok_done += args.batch * args.seq
            lv = float(loss.detach().item())
            losses.append(lv)
            if step % args.log_every == 0 or step == 1:
                el = time.time() - t0
                log2("step %d/%d loss %.4f gnorm %.2f lr %.2e %.0f tok/s eta %.1fmin"
                     % (step, args.steps, lv, float(gnorm), lr,
                        tok_done / max(1e-9, el), (args.steps - step) * el / step / 60))
            if step % args.save_every == 0:
                save(step)
            if args.max_minutes and (time.time() - t0) / 60 >= args.max_minutes:
                log2("达到时间预算 %.1f 分钟，提前收尾" % args.max_minutes)
                break
    except KeyboardInterrupt:
        interrupted = True
        log2("收到中断，保存现场")
    except Exception as e:
        log2("训练异常：%s: %s" % (type(e).__name__, e))
        import traceback
        logf.write(traceback.format_exc())
        logf.flush()
        raise

    final_path = save(step, final=True)
    el = time.time() - t0
    head = float(np.mean(losses[:10])) if losses else None
    tail = float(np.mean(losses[-10:])) if losses else None
    report = {
        "preset": args.preset, "params": n_param,
        "params_non_embedding": model.num_params(non_embedding=True),
        "steps": step, "interrupted": interrupted,
        "batch": args.batch, "seq": args.seq, "lr": args.lr,
        "tokens_corpus": n_tokens, "tokens_seen": tok_done,
        "seconds": round(el, 1), "tok_per_s": round(tok_done / max(1e-9, el), 1),
        "init_loss": head, "final_loss": tail,
        "loss_drop_pct": (None if (head is None or tail is None or head == 0)
                          else round((head - tail) / head * 100, 2)),
        "device": str(device), "amp": use_amp,
        "final_ckpt": final_path,
    }
    json.dump(report, open(os.path.join(args.out, "train_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log2("训练结束：steps=%d final_loss=%s %.1fs %.0f tok/s"
         % (step, tail, el, tok_done / max(1e-9, el)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
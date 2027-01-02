# -*- coding: utf-8 -*-
"""阶段 0 冒烟测试：验证前向、反向、梯度与 loss 下降。

不占用 GPU（默认 CPU），可在主线训练并行时运行。
合成数据为确定性映射：next = (cur * 7 + 3) % vocab，模型可快速拟合，
用 loss 单调下降证明整条链路（RoPE / GQA / SwiGLU / 反传 / 优化器）可用。

运行：
  F:\\env\\python311\\python.exe F:\\mingyan\\foundation\\src\\train\\smoke_test.py --steps 120
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from src.config import get_config
from src.model.mingyan_lm import MingYanLM


STATE = 64  # 合成数据的状态空间，映射只在 64 个 token 上循环，保证可学


def next_state(x):
    return (x * 3 + 1) % STATE


def make_batch(batch, seq, vocab, device, gen):
    """合成序列：next = (cur * 3 + 1) % STATE。

    状态空间只有 64，模型只需学会一张 64 项映射表即可把 loss 压到很低，
    足以证明前向、反向、优化器与 RoPE/GQA 数值链路可用。
    """
    start = torch.randint(0, STATE, (batch, 1), generator=gen)
    seqs = [start]
    cur = start
    for _ in range(seq):
        cur = next_state(cur)
        seqs.append(cur)
    data = torch.cat(seqs, dim=1)                # [B, seq+1]
    return data[:, :-1].contiguous().to(device), data[:, 1:].contiguous().to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="S1")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "smoke"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    cfg = get_config(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq)

    model = MingYanLM(cfg).to(args.device)
    total = model.num_params()
    non_emb = model.num_params(non_embedding=True)
    print(f"[cfg] preset={args.preset} d_model={cfg.d_model} layer={cfg.n_layer} "
          f"head={cfg.n_head}/{cfg.n_kv_head} d_ff={cfg.d_ff} vocab={cfg.vocab_size}", flush=True)
    print(f"[param] total={total/1e6:.2f}M non_embed={non_emb/1e6:.2f}M", flush=True)

    # 前向形状自检
    xb, yb = make_batch(2, 16, cfg.vocab_size, args.device, gen)
    logits, loss0 = model(xb, yb)
    assert logits.shape == (2, 16, cfg.vocab_size), logits.shape
    assert torch.isfinite(loss0), "初始 loss 非法"
    print(f"[check] forward ok, shape={tuple(logits.shape)}, init_loss={loss0.item():.4f} "
          f"(≈ln(vocab)={torch.log(torch.tensor(float(cfg.vocab_size))).item():.4f})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.05, 1 - s / args.steps))

    losses = []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        xb, yb = make_batch(args.batch, args.seq, cfg.vocab_size, args.device, gen)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            print(f"[step {step:4d}/{args.steps}] loss={loss.item():.4f} "
                  f"gnorm={gnorm.item():.3f} lr={sched.get_last_lr()[0]:.2e} "
                  f"el={el:.1f}s eta={el/step*(args.steps-step):.1f}s", flush=True)

    head = sum(losses[:10]) / 10
    tail = sum(losses[-10:]) / 10
    drop = (head - tail) / head * 100 if head else 0
    print(f"[result] first10={head:.4f} last10={tail:.4f} drop={drop:.1f}% "
          f"total={time.time()-t0:.1f}s", flush=True)

    # 生成自检：给训练分布内的上下文前缀，贪心预测下一个 token 应与真值一致
    model.eval()
    hits = 0
    trials = 8
    with torch.no_grad():
        for _ in range(trials):
            xb_g, yb_g = make_batch(1, 16, cfg.vocab_size, args.device, gen)
            prompt = xb_g[:, :8]
            out = model.generate(prompt, max_new_tokens=1, temperature=0.0)
            hits += int(out[0, -1].item() == yb_g[0, 7].item())
    print(f"[gen] 上下文贪心预测命中 {hits}/{trials}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    report = {
        "preset": args.preset, "steps": args.steps, "batch": args.batch, "seq": args.seq,
        "params_total": total, "params_non_embed": non_emb,
        "init_loss": round(loss0.item(), 4),
        "first10_avg": round(head, 4), "last10_avg": round(tail, 4), "drop_pct": round(drop, 2),
        "seconds": round(time.time() - t0, 1),
        "gen_hits": hits, "gen_trials": trials,
        "passed": bool(drop > 30 and torch.isfinite(loss)),
        "losses": [round(v, 4) for v in losses],
    }
    path = os.path.join(args.out, "smoke_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[save] {path}", flush=True)
    print("[verdict]", "PASS" if report["passed"] else "FAIL", flush=True)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""铭言 v7：面向全社会的通用助手训练
相对 v6 的三项核心改造：
1. 定位：剥离企业问答人格，改为面向所有人的通用助手
2. 规模：语料从 4.9k 条扩到 20 万+ 条，序列 packing 填满 2048（v6 动态 pad 有大量零填充算力浪费）
3. 全功率：128 核并行预处理 + 多进程数据预取 + CPU 侧承载优化器状态更新
"""
import json
import math
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

random.seed(20261230)
np.random.seed(20261230)
torch.manual_seed(20261230)

MODEL = "/hy-tmp/mingyan/models/qwen3-4b"
DATA = os.environ.get("DATA", "/hy-tmp/mingyan/data/mingyan_train_v7.jsonl")
OUT = os.environ.get("OUT", "/hy-tmp/mingyan/out_mingyan_v7")

BS = int(os.environ.get("BS", 4))
GA = int(os.environ.get("GA", 2))
EPOCHS = int(os.environ.get("EPOCHS", 1))
LR = float(os.environ.get("LR", 2e-4))
MAXLEN = int(os.environ.get("MAXLEN", 2048))
GRAD_CKPT = os.environ.get("GRAD_CKPT", "1")
NPROC = 96          # 预处理并行进程数（CPU 打满）
NW = 24             # DataLoader 进程数
GRAD_CKPT = True
CACHE = f"/hy-tmp/mingyan/cache/{os.environ.get('CACHE_TAG', 'v7')}_packed_{MAXLEN}.npy"

_TOK = None


def _init_worker(model_path):
    global _TOK
    import warnings
    warnings.filterwarnings("ignore")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    _TOK = AutoTokenizer.from_pretrained(model_path)


def _encode_lines(lines):
    """把一批原始 jsonl 行编码为 token id 列表"""
    global _TOK
    tok = _TOK
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        msgs = d.get("messages") or []
        if not msgs:
            continue
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            continue
        ids = tok(text, truncation=False, add_special_tokens=False)["input_ids"]
        if 16 <= len(ids):
            out.append(ids)
    return out


def cpu_usage():
    try:
        with open("/proc/stat") as f:
            a = [int(x) for x in f.readline().split()[1:]]
        idle = a[3] + a[4]
        total = sum(a)
        return idle, total
    except Exception:
        return 0, 1


def main():
    t_all = time.time()

    # ---------------- 阶段 A：128 核并行编码（结果缓存到磁盘） ----------------
    arr = None
    if os.path.exists(CACHE):
        arr = np.load(CACHE, mmap_mode=None)
        print(f"[A] 命中缓存 {CACHE}，shape={arr.shape}", flush=True)
    else:
        print(f"[A] 并行编码，进程数={NPROC}", flush=True)
        with open(DATA, encoding="utf-8") as f:
            lines = f.readlines()
        print(f"    原始样本 {len(lines)} 条", flush=True)

        chunks = [lines[i::NPROC] for i in range(NPROC)]
        t0 = time.time()
        with mp.Pool(NPROC, initializer=_init_worker, initargs=(MODEL,)) as pool:
            results = pool.map(_encode_lines, chunks, chunksize=1)
        seqs = [s for r in results for s in r]
        print(f"    编码完成 {len(seqs)} 条，耗时 {time.time()-t0:.1f}s", flush=True)
        del lines, results

        # ---------------- 阶段 B：packing，填满 2048 ----------------
        tok = AutoTokenizer.from_pretrained(MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        eos = tok.eos_token_id
        pad = tok.pad_token_id

        random.shuffle(seqs)
        packed, cur = [], []
        for s in seqs:
            if len(s) >= MAXLEN:
                if cur:
                    packed.append(cur)
                    cur = []
                packed.append(s[:MAXLEN])
                continue
            if len(cur) + len(s) + 1 > MAXLEN:
                packed.append(cur)
                cur = []
            cur.extend(s)
            cur.append(eos)
        if cur:
            packed.append(cur)

        arr = np.full((len(packed), MAXLEN), pad, dtype=np.int32)
        for i, s in enumerate(packed):
            arr[i, :len(s)] = np.asarray(s, dtype=np.int32)
        del packed, seqs
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.save(CACHE, arr)
        print(f"[B] packed 已缓存 -> {CACHE}", flush=True)

    nreal = int(arr.size)
    spe = len(arr) // BS
    print(f"[B] packed {len(arr)} 条 x {MAXLEN}，约真实 token {nreal/1e6:.1f}M", flush=True)
    print(f"    每 epoch {spe} 步，共 {spe*EPOCHS} 步，BS={BS} GA={GA}", flush=True)

    # ---------------- 阶段 C：模型与 LoRA ----------------
    print("[C] 加载模型...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                device_map={"": "cuda:0"})
    if GRAD_CKPT:
        if os.environ.get("GRAD_CKPT", "1") == "1":
            model.gradient_checkpointing_enable()
            # ---- 选择性梯度检查点：每 SKIP 层跳过 1 层重算，用闲置显存换时间 ----
            _skip = int(os.environ.get("GCKPT_SKIP", "0") or 0)
            if _skip > 1:
                import itertools
                _cnt = itertools.count()
                _gm = None
                for _m in model.modules():
                    if type(_m).__name__ == "Qwen3Model" and hasattr(_m, "_gradient_checkpointing_func"):
                        _gm = _m
                        break
                _orig = _gm._gradient_checkpointing_func

                def _selective(func, *args, **kwargs):
                    if next(_cnt) % _skip == 0:
                        return func(*args, **kwargs)
                    return _orig(func, *args, **kwargs)

                _gm._gradient_checkpointing_func = _selective
                print(f"[C] 选择性重算已启用：每 {_skip} 层跳过 1 层", flush=True)
        model.enable_input_require_grads()
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()


    # ---------------- CPU 侧承载优化器状态（向量化 + 全核并行） ----------------
    NTH = int(os.environ.get("CPU_THREADS", os.cpu_count() or 8))
    torch.set_num_threads(NTH)

    class CpuOffloadAdamW:
        """把所有 LoRA 参数拼成一个连续 buffer，6 次大向量运算完成更新，
        让 CPU 全部核心参与，而不是逐个张量串行。"""

        def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
            self.params = [p for p in params if p.requires_grad]
            self.shapes = [p.shape for p in self.params]
            self.sizes = [int(p.numel()) for p in self.params]
            self.total = int(sum(self.sizes))
            self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
            self.master = torch.zeros(self.total, dtype=torch.float32)
            self.m = torch.zeros(self.total, dtype=torch.float32)
            self.v = torch.zeros(self.total, dtype=torch.float32)
            self.gbuf = torch.zeros(self.total, dtype=torch.float32)
            off = 0
            for p, n in zip(self.params, self.sizes):
                self.master[off:off + n] = p.detach().float().cpu().reshape(-1)
                off += n
            self.t = 0
            print(f"[OPT] CPU 优化器向量化：{self.total/1e6:.1f}M 参数, {NTH} 线程", flush=True)

        @torch.no_grad()
        def step(self):
            off = 0
            for p, n in zip(self.params, self.sizes):
                if p.grad is None:
                    self.gbuf[off:off + n].zero_()
                else:
                    self.gbuf[off:off + n].copy_(p.grad.detach().float().cpu().reshape(-1))
                off += n
            g = self.gbuf
            self.t += 1
            c1 = 1 - self.b1 ** self.t
            c2 = 1 - self.b2 ** self.t
            self.m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            self.v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            denom = self.v.sqrt_()
            denom.div_(math.sqrt(c2))
            denom.add_(self.eps)
            if self.wd:
                self.master.mul_(1 - self.lr * self.wd)
            self.master.addcdiv_(self.m, denom, value=-self.lr / c1)
            off = 0
            for p, n in zip(self.params, self.sizes):
                p.data.copy_(self.master[off:off + n].reshape(p.shape).to(p.device, dtype=p.dtype))
                off += n
            return None

        def zero_grad(self, set_to_none=True):
            for p in self.params:
                if p.grad is not None:
                    p.grad = None

    opt = CpuOffloadAdamW([p for p in model.parameters() if p.requires_grad], lr=LR)


    class PackedDS(Dataset):
        def __init__(self, a):
            self.a = a

        def __len__(self):
            return len(self.a)

        def __getitem__(self, i):
            return torch.from_numpy(self.a[i])

    dl = DataLoader(PackedDS(arr), batch_size=BS, shuffle=True, drop_last=True,
                    num_workers=NW, pin_memory=True, persistent_workers=True,
                    prefetch_factor=6)

    # ---------------- 阶段 D：训练 ----------------
    print("[D] 开始训练", flush=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    gstep, step = 0, 0
    acc, cnt = 0.0, 0
    last_i, last_t = cpu_usage()
    cpu_now = 0.0
    for ep in range(EPOCHS):
        for batch in dl:
            inp = batch.long().cuda(non_blocking=True)
            lab = inp.clone()
            out = model(input_ids=inp, labels=lab)
            loss = out.loss / GA
            loss.backward()
            step += 1
            acc += loss.item() * GA
            cnt += 1
            if step % GA == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters()
                                                if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
                gstep += 1
            if step <= 30 or step % 20 == 0:
                el = time.time() - t0
                cur_i, cur_t = cpu_usage()
                if cur_t > last_t:
                    cpu_now = (1 - (cur_i - last_i) / (cur_t - last_t)) * 100
                last_i, last_t = cur_i, cur_t
                tok_s = step * BS * MAXLEN / el
                print(f"ep{ep+1} step {step}/{spe*EPOCHS} optstep={gstep} loss={acc/cnt:.4f} "
                      f"vram={torch.cuda.max_memory_allocated()/2**30:.1f}G "
                      f"cpu={cpu_now:.0f}% {tok_s:.0f}tok/s {el:.0f}s", flush=True)
                acc, cnt = 0.0, 0

    print(f"[D] 训练完成，总耗时 {(time.time()-t0)/3600:.2f}h", flush=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print("已保存:", OUT, flush=True)
    print(f"全流程 {(time.time()-t_all)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()

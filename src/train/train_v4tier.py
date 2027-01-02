# -*- coding: utf-8 -*-
"""铭言 MingYan v10 —— 双 P100 全功率 DDP 训练（Windows 适配）

为什么不用标准 DDP：
    PyTorch 的 Windows 版不带 NCCL，gloo 后端不支持 CUDA 张量 all-reduce，
    因此无法直接用 nn.parallel.DistributedDataParallel 同步 GPU 梯度。
方案：
    每卡独立进程各持一份 fp16 模型；反向结束后把 LoRA 梯度搬到 CPU float32，
    用 gloo（CPU 张量）做 all-reduce 求平均；rank0 用 CPU 向量化 AdamW 更新主权重，
    再 broadcast 主权重回各卡。通信量可控（约 66M 参数 = 264 MB/步），
    避免浮点漂移，两卡参数严格一致。
"""
import json
import math
import os
import random
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = r"F:\mingyan\Qwen3-4B-Instruct-2507"
DATA = os.environ.get("DATA", r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl")
OUT = os.environ.get("OUT", r"F:\mingyan\out_mingyan_v10")
LOG = os.environ.get("LOG", r"F:\mingyan\logs\train_v10.log")

BS = int(os.environ.get("BS", 2))          # 每卡 batch
GA = int(os.environ.get("GA", 2))
EPOCHS = int(os.environ.get("EPOCHS", 1))
LR = float(os.environ.get("LR", 1e-4))
MAXLEN = int(os.environ.get("MAXLEN", 1536))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 0))
TIME_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", 0))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", 250))
NW = int(os.environ.get("NW", 2))
CACHE = os.environ.get("CACHE", rf"F:\mingyan\cache\v9_packed_{MAXLEN}.npy")
LOSS_SCALE0 = float(os.environ.get("LOSS_SCALE", 256))

# 学习率调度（默认 none 保持历史行为）
SCHED = os.environ.get("SCHED", "none").strip().lower()   # none | cosine | linear
WARMUP = int(os.environ.get("WARMUP", 0))                 # 预热更新步数
MIN_LR_RATIO = float(os.environ.get("MIN_LR_RATIO", 0.1))

# 三档继续训练：适配器秩按档设定（pro=64 / flash=32 / air=16），alpha==r 与融合后 scale 保持 1
TIER = os.environ.get("TIER", "v4pro").strip()
LORA_R = int(os.environ.get("LORA_R", 32))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", LORA_R))

RANK = 0
LRANK = 0
WORLD = 1
_logf = None


def log(msg):
    global _logf
    if RANK != 0:
        return
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _logf is None:
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            _logf = open(LOG, "a", encoding="utf-8")
        _logf.write(line + "\n")
        _logf.flush()
    except Exception:
        pass


def lr_at(opt_step, total_opt_steps):
    """按更新步计算学习率：warmup 线性升温 + cosine/linear 衰减"""
    if SCHED == "none" or total_opt_steps <= 0:
        return LR
    if WARMUP > 0 and opt_step < WARMUP:
        return LR * float(opt_step + 1) / float(WARMUP)
    span = max(1.0, float(total_opt_steps - WARMUP))
    prog = min(max((opt_step - WARMUP) / span, 0.0), 1.0)
    if SCHED == "linear":
        factor = 1.0 - prog * (1.0 - MIN_LR_RATIO)
    else:
        factor = MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return LR * factor


class PackedDS(Dataset):
    def __init__(self, a):
        self.a = a

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return torch.from_numpy(self.a[i])


class CpuAdam:
    """CPU 向量化 AdamW + 分布式梯度汇聚"""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
        self.params = [p for p in params if p.requires_grad]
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
        log(f"[OPT] CPU 向量化 AdamW：{self.total/1e6:.2f}M 参数")

    @torch.no_grad()
    def collect(self, inv_scale=1.0):
        """把本卡 LoRA 梯度搬到 p 内 CPU 缓冲，返回是否全部有限"""
        off = 0
        for p, n in zip(self.params, self.sizes):
            if p.grad is None:
                self.gbuf[off:off + n].zero_()
            else:
                g = p.grad.detach().float()
                if not torch.isfinite(g).all():
                    return False
                self.gbuf[off:off + n].copy_((g * inv_scale).cpu().reshape(-1))
            off += n
        return True

    def allreduce(self):
        dist.all_reduce(self.gbuf, op=dist.ReduceOp.SUM)
        self.gbuf.div_(WORLD)

    @torch.no_grad()
    def apply(self, clip=1.0):
        """rank0 执行参数更新；其他 rank 跳过（随后 broadcast 覆盖）"""
        g = self.gbuf
        gn = float(g.dot(g)) ** 0.5
        if clip and clip > 0 and gn > clip:
            g.mul_(clip / (gn + 1e-6))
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
        return gn

    @torch.no_grad()
    def writeback(self):
        off = 0
        for p, n in zip(self.params, self.sizes):
            p.data.copy_(self.master[off:off + n].reshape(p.shape).to(p.device, dtype=p.dtype))
            off += n

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad = None


def save_adapter(model, tok, tag):
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d)
    if tag == "final" and RANK == 0:
        tok.save_pretrained(d)
    log(f"[E] 适配器已保存 {d}")


def main():
    t_all = time.time()
    torch.cuda.set_device(LRANK)
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=60))
    log("=" * 70)
    log(f"铭言 {TIER} 三档集中训练启动 WORLD={WORLD} 本进程 rank={RANK} cuda:{LRANK} LORA_R={LORA_R} alpha={LORA_ALPHA}")
    log(f"MODEL={MODEL} OUT={OUT}")
    log(f"每卡BS={BS} 全局BS={BS*WORLD} GA={GA} LR={LR} MAXLEN={MAXLEN} EPOCHS={EPOCHS} "
        f"TIME_BUDGET_H={TIME_BUDGET_H} MAX_STEPS={MAX_STEPS}")

    random.seed(20261231 + RANK)
    np.random.seed(20261231 + RANK)
    torch.manual_seed(20261231 + RANK)

    if not os.path.exists(CACHE):
        log(f"!! 缺少 packed 缓存 {CACHE}，请先用单卡脚本构建")
        dist.destroy_process_group()
        return
    arr = np.load(CACHE)
    ds = PackedDS(arr)
    sampler = DistributedSampler(ds, num_replicas=WORLD, rank=RANK, shuffle=True, drop_last=True)
    spe = len(sampler) // BS
    total_steps = spe * EPOCHS
    total_opt_steps = max(1, total_steps // max(1, GA))
    log(f"[B] packed {len(arr)} x {MAXLEN}；本卡每 epoch {spe} 步，计划 {total_steps} 步")
    if SCHED != "none":
        log(f"[B] LR 调度={SCHED} base={LR:g} warmup={WARMUP} min_ratio={MIN_LR_RATIO} 总更新 {total_opt_steps}")

    log("[C] 加载模型...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map={"": f"cuda:{LRANK}"}, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    # ---- 热启动：从既有适配器继续训练 ----
    INIT_ADAPTER = os.environ.get("INIT_ADAPTER", "")
    if INIT_ADAPTER and os.path.isdir(INIT_ADAPTER):
        import glob as _g
        from peft import set_peft_model_state_dict
        _sd = None
        _sf = os.path.join(INIT_ADAPTER, "adapter_model.safetensors")
        if os.path.exists(_sf):
            from safetensors.torch import load_file as _sf_load
            _sd = _sf_load(_sf)
        else:
            _bin = os.path.join(INIT_ADAPTER, "adapter_model.bin")
            if os.path.exists(_bin):
                _sd = torch.load(_bin, map_location="cpu")
        if _sd:
            _res = set_peft_model_state_dict(model, _sd)
            if RANK == 0:
                _msg = _res[0] if isinstance(_res, tuple) else _res
                log(f"[I] 热启动载入适配器 {INIT_ADAPTER} keys={len(_sd)} unexpected={len(_msg) if _msg else 0}")
        elif RANK == 0:
            log(f"[W] 热启动路径无适配器权重，按随机初始化继续: {INIT_ADAPTER}")
    model.train()
    if RANK == 0:
        model.print_trainable_parameters()

    opt = CpuAdam([p for p in model.parameters() if p.requires_grad], lr=LR)

    dl = DataLoader(ds, batch_size=BS, sampler=sampler, drop_last=True,
                    num_workers=NW, pin_memory=True, persistent_workers=(NW > 0),
                    prefetch_factor=4 if NW > 0 else None)

    log("[D] 开始训练")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    step, opt_step = 0, 0
    acc, cnt = 0.0, 0
    scale = LOSS_SCALE0
    ok_streak = 0
    skipped = 0
    best_tps = 0.0
    reason = "epochs"

    for ep in range(EPOCHS):
        sampler.set_epoch(ep)
        for batch in dl:
            if TIME_BUDGET_H > 0 and (time.time() - t0) / 3600 >= TIME_BUDGET_H:
                reason = "budget"
                break
            if MAX_STEPS > 0 and step >= MAX_STEPS:
                reason = "maxsteps"
                break
            try:
                inp = batch.long().to(f"cuda:{LRANK}", non_blocking=True)
                lab = inp.clone()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = model(input_ids=inp, labels=lab).loss
                lv = float(loss.item())
            except torch.cuda.OutOfMemoryError:
                log(f"!! step {step+1} OOM(前向) rank{RANK}，跳过")
                opt.zero_grad(); torch.cuda.empty_cache()
                continue

            finite = math.isfinite(lv)
            flag = torch.tensor([1.0 if finite else 0.0])
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if float(flag.item()) < 0.5:
                log(f"!! step {step+1} 有卡 loss 非有限，整组跳过并降 scale")
                opt.zero_grad()
                scale = max(scale / 2, 1.0)
                skipped += 1
                continue

            try:
                (loss / GA * scale).backward()
            except torch.cuda.OutOfMemoryError:
                log(f"!! step {step+1} OOM(反向) rank{RANK}，跳过")
                opt.zero_grad(); torch.cuda.empty_cache()
                continue

            step += 1
            acc += lv
            cnt += 1

            if step % GA == 0:
                ok = opt.collect(inv_scale=1.0 / scale)
                fg = torch.tensor([1.0 if ok else 0.0])
                dist.all_reduce(fg, op=dist.ReduceOp.MIN)
                if float(fg.item()) < 0.5:
                    log(f"!! step {step} 梯度非有限，整组丢弃并降 scale")
                    opt.zero_grad()
                    scale = max(scale / 2, 1.0)
                    ok_streak = 0
                    skipped += 1
                    continue
                opt.allreduce()
                if RANK == 0:
                    opt.lr = lr_at(opt_step, total_opt_steps)
                    opt.apply(clip=1.0)
                dist.broadcast(opt.master, src=0)
                opt.writeback()
                opt.zero_grad()
                opt_step += 1
                ok_streak += 1
                if ok_streak >= 50 and scale < 8192:
                    scale *= 2
                    ok_streak = 0

            if step <= 10 or step % 20 == 0:
                el = time.time() - t0
                tps = step * BS * WORLD * MAXLEN / max(el, 1e-6)
                best_tps = max(best_tps, tps)
                vram = torch.cuda.max_memory_allocated() / 2**30
                eta_h = (total_steps - step) * (el / max(step, 1)) / 3600
                log(f"ep{ep+1} step {step}/{total_steps} opt={opt_step} loss={acc/max(cnt,1):.4f} "
                    f"scale={scale:.0f} skip={skipped} lr={opt.lr:.2e} vram={vram:.1f}G "
                    f"{tps:.0f}tok/s el={el/60:.1f}min eta={eta_h:.2f}h")
                acc, cnt = 0.0, 0
            if SAVE_EVERY > 0 and step % SAVE_EVERY == 0 and RANK == 0:
                save_adapter(model, tok, f"ckpt-{step}")
            if step % 20 == 0 and RANK == 0:
                try:
                    json.dump({"step": step, "optstep": opt_step, "epoch": ep + 1,
                               "world": WORLD, "best_tps": round(best_tps, 1),
                               "skipped": skipped, "scale": scale,
                               "elapsed_s": round(time.time() - t0, 1),
                               "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
                              open(os.path.join(OUT, "_state.json"), "w", encoding="utf-8"),
                              ensure_ascii=False)
                except Exception:
                    pass
        if reason in ("budget", "maxsteps"):
            break

    log(f"[D] 训练结束 reason={reason} 步数={step} 耗时 {(time.time()-t0)/3600:.2f}h 吞吐 {best_tps:.0f}tok/s")
    dist.barrier()
    if RANK == 0:
        save_adapter(model, tok, "final")
    dist.barrier()
    if RANK == 0:
        log(f"全流程 {(time.time()-t_all)/3600:.2f}h")
    dist.destroy_process_group()


def _worker(idx):
    global RANK, LRANK, WORLD
    world = int(os.environ.get("NPROC", 2))
    RANK, LRANK, WORLD = idx, idx, world
    os.environ["RANK"] = str(idx)
    os.environ["LOCAL_RANK"] = str(idx)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29512")
    main()


if __name__ == "__main__":
    import torch.multiprocessing as _mp
    _n = int(os.environ.get("NPROC", 2))
    os.environ["NPROC"] = str(_n)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29512")
    _mp.spawn(_worker, nprocs=_n, join=True)

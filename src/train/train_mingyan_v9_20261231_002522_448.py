# -*- coding: utf-8 -*-
"""铭言 MingYan v9 训练（Windows / Tesla P100 适配版）

相对服务器版 src/train_v7.py 的改造：
1. 全路径指向 F 盘（数据/缓存/输出/日志），不在其他盘落任何文件
2. dtype: bfloat16 -> float16（P100 sm_60 无原生 bf16），配合静态 loss scale + 溢出自动降档
3. 去掉 /proc/stat，改用 psutil
4. Windows spawn：预处理进程数与 DataLoader worker 下调
5. 增加 MAX_STEPS / TIME_BUDGET_H 双熔断、周期性保存适配器、逐步日志落盘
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

# ---------------- 路径（全部在 F 盘） ----------------
MODEL = r"F:\mingyan\Qwen3-4B-Instruct-2507"
DATA = os.environ.get("DATA", r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl")
OUT = os.environ.get("OUT", r"F:\mingyan\out_mingyan_v9")
LOG = os.environ.get("LOG", r"F:\mingyan\logs\train_v9.log")

BS = int(os.environ.get("BS", 2))
GA = int(os.environ.get("GA", 4))
EPOCHS = int(os.environ.get("EPOCHS", 3))
LR = float(os.environ.get("LR", 1.5e-4))
MAXLEN = int(os.environ.get("MAXLEN", 1536))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 0))
TIME_BUDGET_H = float(os.environ.get("TIME_BUDGET_H", 0))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", 300))
NPROC = int(os.environ.get("NPROC", 32))
NW = int(os.environ.get("NW", 2))
CACHE_TAG = os.environ.get("CACHE_TAG", "v9")
CACHE = os.environ.get("CACHE", rf"F:\mingyan\cache\{CACHE_TAG}_packed_{MAXLEN}.npy")
DTYPE = os.environ.get("DTYPE", "float16")
DEVICE = os.environ.get("DEVICE", "cuda:0")
LOSS_SCALE0 = float(os.environ.get("LOSS_SCALE", 256))

random.seed(20261231)
np.random.seed(20261231)
torch.manual_seed(20261231)

_TOK = None
_logf = None


def log(msg):
    global _logf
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


def _init_worker(model_path):
    global _TOK
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    _TOK = AutoTokenizer.from_pretrained(model_path)


def _encode_lines(lines):
    global _TOK
    tok = _TOK
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if len(ln) > 1_000_000:      # 单行超 1MB 的残块直接跳过，避免 tokenizer 卡死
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


def build_packed():
    log(f"[A] 并行编码 DATA={DATA} NPROC={NPROC}")
    # 源数据含少量非法 UTF-8 字节与超长行，按二进制读入后容错解码
    with open(DATA, "rb") as f:
        lines = [ln.decode("utf-8", errors="replace") for ln in f]
    log(f"    原始行 {len(lines)}")
    chunks = [lines[i::NPROC] for i in range(NPROC)]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(NPROC, initializer=_init_worker, initargs=(MODEL,)) as pool:
        results = pool.map(_encode_lines, chunks, chunksize=1)
    seqs = [s for r in results for s in r]
    log(f"    编码完成 {len(seqs)} 条，耗时 {time.time()-t0:.1f}s")
    del lines, results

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
    log(f"[B] packed 已缓存 -> {CACHE} shape={arr.shape} dtype={arr.dtype}")
    return arr


class PackedDS(Dataset):
    def __init__(self, a):
        self.a = a

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return torch.from_numpy(self.a[i])


class CpuOffloadAdamW:
    """LoRA 参数拼接成连续 buffer，CPU 全核向量化更新；不保存任何 GPU 优化器状态"""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, wd=0.0, threads=None):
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
        log(f"[OPT] CPU 向量化优化器：{self.total/1e6:.2f}M 参数, 线程={threads}")

    @torch.no_grad()
    def step(self, inv_scale=1.0, clip=1.0):
        """inv_scale: 梯度还原系数（抵消 loss scale）；返回 (grad_norm, finite)"""
        off = 0
        sq = 0.0
        finite = True
        for p, n in zip(self.params, self.sizes):
            if p.grad is None:
                self.gbuf[off:off + n].zero_()
            else:
                g = p.grad.detach().float()
                if not torch.isfinite(g).all():
                    finite = False
                    break
                g = (g * inv_scale).cpu().reshape(-1)
                self.gbuf[off:off + n].copy_(g)
                sq += float(g.dot(g))
            off += n
        if not finite:
            return float("nan"), False
        gn = math.sqrt(sq)
        g = self.gbuf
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
        off = 0
        for p, n in zip(self.params, self.sizes):
            p.data.copy_(self.master[off:off + n].reshape(p.shape).to(p.device, dtype=p.dtype))
            off += n
        return gn, True

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if p.grad is not None:
                p.grad = None


def save_adapter(model, tok, out, tag):
    d = os.path.join(out, tag)
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d)
    if tag == "final":
        tok.save_pretrained(d)
    log(f"[E] 适配器已保存 {d}")
    return d


def main():
    t_all = time.time()
    log("=" * 70)
    log("铭言 v9 训练启动")
    log(f"MODEL={MODEL}")
    log(f"DATA={DATA} OUT={OUT}")
    log(f"BS={BS} GA={GA} EPOCHS={EPOCHS} LR={LR} MAXLEN={MAXLEN} DTYPE={DTYPE} DEVICE={DEVICE} "
        f"MAX_STEPS={MAX_STEPS} TIME_BUDGET_H={TIME_BUDGET_H} LOSS_SCALE={LOSS_SCALE0}")

    tdtype = torch.float16 if DTYPE == "float16" else torch.bfloat16

    arr = None
    if os.path.exists(CACHE):
        try:
            arr = np.load(CACHE)
            if arr.ndim != 2 or arr.dtype != np.int32:
                raise ValueError(f"bad cache shape/dtype {arr.shape} {arr.dtype}")
            log(f"[A] 命中缓存 {CACHE} shape={arr.shape}")
        except Exception as e:
            log(f"[A] 缓存不可用({e!r})，重建")
            arr = None
    if arr is None:
        arr = build_packed()

    nreal = int(arr.size)
    spe = max(1, len(arr) // BS)
    total_steps = spe * EPOCHS
    log(f"[B] packed {len(arr)} x {MAXLEN}，真实 token 约 {nreal/1e6:.1f}M；每 epoch {spe} 步，计划 {total_steps} 步")

    log("[C] 加载模型...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=tdtype, device_map={"": DEVICE}, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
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

    NTH = int(os.environ.get("CPU_THREADS", os.cpu_count() or 8))
    torch.set_num_threads(NTH)
    opt = CpuOffloadAdamW([p for p in model.parameters() if p.requires_grad], lr=LR, threads=NTH)

    dl = DataLoader(PackedDS(arr), batch_size=BS, shuffle=True, drop_last=True,
                    num_workers=NW, pin_memory=True,
                    persistent_workers=(NW > 0),
                    prefetch_factor=4 if NW > 0 else None)

    log("[D] 开始训练")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    gstep, step = 0, 0
    acc, cnt = 0.0, 0
    best_tps = 0.0
    scale = LOSS_SCALE0
    ok_streak = 0
    skipped = 0
    reason = "epochs"
    try:
        import psutil
    except Exception:
        psutil = None

    try:
        for ep in range(EPOCHS):
            for batch in dl:
                if TIME_BUDGET_H > 0 and (time.time() - t0) / 3600 >= TIME_BUDGET_H:
                    reason = "budget"
                    break
                if MAX_STEPS > 0 and step >= MAX_STEPS:
                    reason = "maxsteps"
                    break
                try:
                    inp = batch.long().to(DEVICE, non_blocking=True)
                    lab = inp.clone()
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DTYPE == "float16")):
                        loss = model(input_ids=inp, labels=lab).loss
                    lv = float(loss.item())
                except torch.cuda.OutOfMemoryError:
                    log(f"!! step {step+1} CUDA OOM(前向)，跳过该 batch")
                    opt.zero_grad(); torch.cuda.empty_cache()
                    try:
                        del inp, lab, loss
                    except Exception:
                        pass
                    continue
                if not math.isfinite(lv):
                    log(f"!! step {step+1} loss 非有限，跳过并降 scale -> {scale/2}")
                    opt.zero_grad()
                    scale = max(scale / 2, 1.0)
                    skipped += 1
                    continue
                try:
                    (loss / GA * scale).backward()
                except torch.cuda.OutOfMemoryError:
                    log(f"!! step {step+1} CUDA OOM(反向)，跳过该 batch")
                    opt.zero_grad(); torch.cuda.empty_cache()
                    try:
                        del inp, lab, loss
                    except Exception:
                        pass
                    continue
                step += 1
                acc += lv
                cnt += 1
                if step % GA == 0:
                    gn, ok = opt.step(inv_scale=1.0 / scale, clip=1.0)
                    if ok:
                        opt.zero_grad()
                        gstep += 1
                        ok_streak += 1
                        if ok_streak >= 50 and scale < 8192:
                            scale *= 2
                            ok_streak = 0
                        gn_last = gn
                    else:
                        log(f"!! step {step} 梯度非有限，丢弃该步并降 scale -> {scale/2}")
                        opt.zero_grad()
                        scale = max(scale / 2, 1.0)
                        ok_streak = 0
                        skipped += 1

                if step <= 20 or step % 20 == 0:
                    el = time.time() - t0
                    tps = step * BS * MAXLEN / max(el, 1e-6)
                    best_tps = max(best_tps, tps)
                    cpu = psutil.cpu_percent(interval=None) if psutil else -1
                    vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else -1
                    eta_h = (total_steps - step) * (el / max(step, 1)) / 3600
                    log(f"ep{ep+1} step {step}/{total_steps} opt={gstep} loss={acc/max(cnt,1):.4f} "
                        f"scale={scale:.0f} skip={skipped} vram={vram:.1f}G cpu={cpu:.0f}% "
                        f"{tps:.0f}tok/s el={el/60:.1f}min eta={eta_h:.1f}h")
                    acc, cnt = 0.0, 0
                if SAVE_EVERY > 0 and step % SAVE_EVERY == 0:
                    save_adapter(model, tok, OUT, f"ckpt-{step}")
                if step % 20 == 0:
                    try:
                        json.dump({"step": step, "optstep": gstep, "epoch": ep + 1,
                                   "best_tps": round(best_tps, 1), "skipped": skipped,
                                   "scale": scale,
                                   "elapsed_s": round(time.time() - t0, 1),
                                   "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
                                  open(os.path.join(OUT, "_state.json"), "w", encoding="utf-8"),
                                  ensure_ascii=False)
                    except Exception:
                        pass
            if reason in ("budget", "maxsteps"):
                break
    except KeyboardInterrupt:
        reason = "interrupted"
        log("收到中断，保存当前适配器")
    except Exception as e:
        reason = f"error:{e!r}"
        log(f"!!! 训练异常终止 {e!r}")
        import traceback
        log(traceback.format_exc())

    log(f"[D] 训练结束 reason={reason} 步数={step} 实际耗时 {(time.time()-t0)/3600:.2f}h 峰值 {best_tps:.0f}tok/s")
    try:
        save_adapter(model, tok, OUT, "final")
    except Exception as e:
        log(f"保存失败 {e!r}")
    log(f"全流程 {(time.time()-t_all)/3600:.2f}h")


if __name__ == "__main__":
    main()

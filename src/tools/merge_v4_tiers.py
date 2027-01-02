# -*- coding: utf-8 -*-
"""
MingYan v5-v13 多代 LoRA 融合 -> V4pro / V4flash / V4Air

数学做法（最优秩逼近，非因子近似）：
  每个源的等效增量  dW_i = B_i @ A_i * s_i ,  s_i = alpha_i / r_i
  目标增量          dW   = sum_i w_i * dW_i
  构造 Bw = [B_i*sqrt(w_i*s_i)]  (d_out, k)   k = n_src * r
       Aw = [A_i*sqrt(w_i*s_i)]  (k, d_in)
  则 Bw @ Aw = dW  （精确，无交叉项误差）
  用 QR 把 Bw、Aw 化成小规模问题：Bw = Q R, Aw = Ra^T Qa^T,
      M = R @ Ra^T  (k x k)  ->  SVD(M) = U S V^T
  截断到目标秩 rr：B' = (Q U_rr) * S_rr , A' = (Qa V_rr)^T
  新适配器 alpha = rr, r = rr  => scaling = 1 => B'@A' 即 dW 的最优 rr 秩逼近

三档定位：
  v4pro    r=32  六代全融合（能力面最全）
  v4flash  r=16  后期三代融合（质量优先，体积减半）
  v4air    r=8   最强两代轻量版（最小最快）
"""
import os, sys, json, time, shutil
import torch
from safetensors.torch import load_file, save_file

torch.set_grad_enabled(False)
torch.set_num_threads(min(32, os.cpu_count() or 8))

F = r'F:\mingyan'
OUT_ROOT = os.path.join(F, 'models')
LOG_DIR = os.path.join(F, 'logs')
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

BASE_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'


def pick_v13():
    """优先 v13 final，否则取最新 ckpt"""
    cand = []
    d = os.path.join(F, 'out_mingyan_v13')
    for name in os.listdir(d) if os.path.isdir(d) else []:
        p = os.path.join(d, name, 'adapter_model.safetensors')
        if os.path.exists(p):
            pri = 0 if name == 'final' else 1
            cand.append((pri, os.path.getmtime(p), p, os.path.join(d, name)))
    if not cand:
        raise SystemExit('v13 adapter not found')
    # final 优先；同级取最新 mtime
    cand.sort(key=lambda x: (x[0], -x[1]))
    return cand[0][3], cand[0][2]


V13_DIR, V13_PATH = pick_v13()

SOURCES = {
    'v5':  (os.path.join(F, 'MingYan-4B', 'adapter_model.safetensors'),
            os.path.join(F, 'MingYan-4B', 'adapter_config.json')),
    'v9':  (os.path.join(F, 'out_mingyan_v9', 'ckpt-1600', 'adapter_model.safetensors'),
            os.path.join(F, 'out_mingyan_v9', 'ckpt-1600', 'adapter_config.json')),
    'v10': (os.path.join(F, 'out_mingyan_v10', 'final', 'adapter_model.safetensors'),
            os.path.join(F, 'out_mingyan_v10', 'final', 'adapter_config.json')),
    'v11': (os.path.join(F, 'out_mingyan_v11', 'final', 'adapter_model.safetensors'),
            os.path.join(F, 'out_mingyan_v11', 'final', 'adapter_config.json')),
    'v12': (os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_model.safetensors'),
            os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_config.json')),
    'v13': (V13_PATH, os.path.join(V13_DIR, 'adapter_config.json')),
}

TIERS = [
    dict(name='v4pro', rank=64, desc='六代全融合 · 能力面最全（r=64，融合误差近零）',
         weights={'v5': 0.06, 'v9': 0.10, 'v10': 0.12, 'v11': 0.16, 'v12': 0.22, 'v13': 0.34},
         note='保留 v5 初代通用语料成分，v13 权重最高以保证推理与工具链能力'),
    dict(name='v4flash', rank=32, desc='后期四代融合 · 均衡主力（r=32，融合误差近零）',
         weights={'v10': 0.12, 'v11': 0.22, 'v12': 0.28, 'v13': 0.38},
         note='热启动链上的四代，子空间高度重叠，r=32 即可精确表达'),
    dict(name='v4air', rank=16, desc='最强两代轻量版 · 体积与显存最省（r=16，有损压缩）',
         weights={'v12': 0.30, 'v13': 0.70},
         note='为压低体积做了秩截断，与精确融合有可见偏差，属有意取舍'),
]

log_lines = []
def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    log_lines.append(line)


def load_sources():
    data = {}
    for name, (ap, cp) in SOURCES.items():
        if not os.path.exists(ap):
            log('SKIP %s: missing adapter' % name)
            continue
        cfg = json.load(open(cp, encoding='utf-8'))
        sd = load_file(ap)
        r, alpha = int(cfg['r']), float(cfg['lora_alpha'])
        data[name] = dict(sd=sd, r=r, alpha=alpha, scale=alpha / r, cfg=cfg)
        log('loaded %-4s r=%d alpha=%g scale=%g tensors=%d' % (name, r, alpha, alpha / r, len(sd)))
    return data


def merge_tier(tier, src):
    names = [n for n in tier['weights'] if n in src]
    w = {n: tier['weights'][n] for n in names}
    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    rr = int(tier['rank'])

    # 层前缀
    prefixes = sorted({k[:-len('.lora_A.weight')] for k in src[names[0]]['sd'] if k.endswith('.lora_A.weight')})
    log('%s: sources=%s weights=%s target_rank=%d layers=%d' % (
        tier['name'], names, {k: round(v, 4) for k, v in w.items()}, rr, len(prefixes)))

    out = {}
    err_acc = []
    norm_src = 0.0
    norm_out = 0.0

    for idx, pre in enumerate(prefixes):
        ka, kb = pre + '.lora_A.weight', pre + '.lora_B.weight'
        Bs, As = [], []
        for n in names:
            sd = src[n]['sd']
            s = src[n]['scale']
            g = (w[n] * s) ** 0.5
            Bs.append(sd[kb].to(torch.float32) * g)   # (d_out, r)
            As.append(sd[ka].to(torch.float32) * g)   # (r, d_in)
        Bw = torch.cat(Bs, dim=1)                     # (d_out, k)
        Aw = torch.cat(As, dim=0)                     # (k, d_in)

        Q, R = torch.linalg.qr(Bw, mode='reduced')            # Q (d_out,k) R (k,k)
        Qa, Ra = torch.linalg.qr(Aw.t().contiguous(), mode='reduced')  # Qa (d_in,k) Ra (k,k)
        M = R @ Ra.t()                                        # (k,k)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        take = min(rr, S.shape[0])
        Ur, Sr, Vr = U[:, :take], S[:take], Vh[:take, :].t()

        Bp = (Q @ Ur) * Sr.unsqueeze(0)      # (d_out, take)
        Ap = (Qa @ Vr).t().contiguous()      # (take, d_in)

        out[kb] = Bp.contiguous()
        out[ka] = Ap.contiguous()

        # 数值校验：与精确加权和目标 dW 的相对误差
        dW_src = sum(w[n] * src[n]['scale'] * (src[n]['sd'][kb].to(torch.float32) @ src[n]['sd'][ka].to(torch.float32)) for n in names)
        dW_out = Bp @ Ap
        err_acc.append(((dW_src - dW_out).norm() / dW_src.norm().clamp_min(1e-12)).item())
        norm_src += dW_src.norm().item() ** 2
        norm_out += dW_out.norm().item() ** 2

        if (idx + 1) % 60 == 0:
            log('  %s progress %d/%d' % (tier['name'], idx + 1, len(prefixes)))

    # 写配置
    d = os.path.join(OUT_ROOT, 'MingYan-4B-%s' % tier['name'])
    os.makedirs(d, exist_ok=True)
    ap = os.path.join(d, 'adapter_model.safetensors')
    save_file(out, ap)

    cfg = json.loads(json.dumps(src[names[0]]['cfg']))
    cfg['base_model_name_or_path'] = cfg.get('base_model_name_or_path') or BASE_MODEL
    cfg['r'] = rr
    cfg['lora_alpha'] = rr
    cfg['lora_dropout'] = 0.05
    cfg['use_rslora'] = False
    cfg['inference_mode'] = True
    cfg['fan_in_fan_out'] = False
    cfg['bias'] = 'none'
    json.dump(cfg, open(os.path.join(d, 'adapter_config.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    mean_err = sum(err_acc) / len(err_acc)
    max_err = max(err_acc)
    energy = (norm_out / norm_src) ** 0.5 if norm_src > 0 else 0.0
    size_mb = os.path.getsize(ap) / 1024 / 1024

    log('%s DONE  size=%.2fMB  mean_rel_err=%.4f  max_rel_err=%.4f  energy_keep=%.4f' % (
        tier['name'], size_mb, mean_err, max_err, energy))
    return dict(tier=tier, dir=d, path=ap, size_mb=size_mb, mean_err=mean_err,
                max_err=max_err, energy=energy, sources=names, weights=w,
                rank=rr, cfg=cfg)


def write_readme(res, src_v13):
    d = res['dir']
    lines = []
    lines.append('# MingYan-4B-%s\n' % res['tier']['name'])
    lines.append(res['tier']['desc'] + '\n')
    if res['tier'].get('note'):
        lines.append('> ' + res['tier']['note'] + '\n')
    lines.append('| 项 | 值 |')
    lines.append('| --- | --- |')
    lines.append('| 基座 | %s |' % res['cfg'].get('base_model_name_or_path'))
    lines.append('| 融合来源 | %s |' % ', '.join(res['sources']))
    lines.append('| 融合权重 | %s |' % ', '.join('%s=%.2f' % (k, v) for k, v in res['weights'].items()))
    lines.append('| LoRA 秩 r | %d |' % res['rank'])
    lines.append('| lora_alpha | %d |' % res['cfg']['lora_alpha'])
    lines.append('| 目标模块 | %s |' % ','.join(res['cfg']['target_modules']))
    lines.append('| 参数量级别 | %d 层 × 7 模块 |' % 252)
    lines.append('| 文件大小 | %.2f MB |' % res['size_mb'])
    lines.append('| 平均相对误差 | %.4f |' % res['mean_err'])
    lines.append('| 最大相对误差 | %.4f |' % res['max_err'])
    lines.append('| 增量能量保留 | %.2f%% |' % (res['energy'] * 100))
    lines.append('')
    lines.append('## 说明\n')
    lines.append('- 融合在等效增量空间完成：dW = Σ wᵢ·sᵢ·(BᵢAᵢ)，再做目标秩最优逼近，无因子空间的交叉项误差。')
    lines.append('- 新适配器 alpha = r，scaling = 1，因此 B\'A\' 即为融合增量本身。')
    lines.append('- v13 来源：`%s`' % src_v13)
    lines.append('- 用法：把本目录放到 `app/adapters/` 下，客户端下拉框即可选择；或 `PeftModel.from_pretrained(base, this_dir)`。')
    open(os.path.join(d, 'README.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


def main():
    log('==== MingYan v5-v13 -> V4pro/V4flash/V4Air ====')
    log('v13 source: %s' % V13_PATH)
    src = load_sources()
    results = []
    for tier in TIERS:
        results.append(merge_tier(tier, src))

    for r_ in results:
        write_readme(r_, os.path.relpath(V13_PATH, F))

    log('==== SUMMARY ====')
    for r_ in results:
        log('%-8s r=%-2d %7.2fMB  err_avg=%.4f  energy=%.2f%%  %s' % (
            r_['tier']['name'], r_['rank'], r_['size_mb'], r_['mean_err'],
            r_['energy'] * 100, r_['dir']))

    open(os.path.join(LOG_DIR, 'merge_v4_tiers.log'), 'w', encoding='utf-8').write('\n'.join(log_lines) + '\n')
    json.dump([{k: v for k, v in r_.items() if k not in ('cfg',)} for r_ in results],
              open(os.path.join(LOG_DIR, 'merge_v4_tiers.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2, default=str)
    log('report: F:\\mingyan\\logs\\merge_v4_tiers.json')


if __name__ == '__main__':
    main()
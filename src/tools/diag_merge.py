# -*- coding: utf-8 -*-
"""诊断：v13 各 ckpt 是否真的在变化；顺便测融合 rank-误差曲线"""
import os, json
import torch
from safetensors.torch import load_file

torch.set_grad_enabled(False)
torch.set_num_threads(16)
F = r'F:\mingyan'

CK = {
    'v12final': os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_model.safetensors'),
    'v13-150':  os.path.join(F, 'out_mingyan_v13', 'ckpt-150', 'adapter_model.safetensors'),
    'v13-300':  os.path.join(F, 'out_mingyan_v13', 'ckpt-300', 'adapter_model.safetensors'),
    'v13-450':  os.path.join(F, 'out_mingyan_v13', 'ckpt-450', 'adapter_model.safetensors'),
}

sd = {}
for k, p in CK.items():
    if os.path.exists(p):
        sd[k] = load_file(p)
        print('loaded', k, len(sd[k]))
    else:
        print('MISSING', k)

keys = [k for k in sd['v12final'] if k.endswith('.lora_B.weight')][:4]
print('\n---- pairwise relative diff on sample lora_B tensors ----')
names = list(sd.keys())
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        na, nb = names[a], names[b]
        tot_d, tot_n = 0.0, 0.0
        for k in keys:
            x, y = sd[na][k].float(), sd[nb][k].float()
            tot_d += (x - y).norm().item() ** 2
            tot_n += x.norm().item() ** 2
        print('%-9s vs %-9s  reldiff=%.6f' % (na, nb, (tot_d ** 0.5) / max(tot_n ** 0.5, 1e-12)))

print('\n---- global checksum per ckpt ----')
for n in names:
    s = 0.0
    for k, v in sd[n].items():
        s += float(v.float().abs().sum())
    print('%-9s sum_abs=%.4f' % (n, s))

# rank-error curve for pro recipe, on sampled layers
print('\n---- pro recipe: rank vs relative error (8 sampled layers) ----')
W = {'v5': 0.06, 'v9': 0.10, 'v10': 0.12, 'v11': 0.16, 'v12': 0.22, 'v13': 0.34}
SRC = {
    'v5':  os.path.join(F, 'MingYan-4B', 'adapter_model.safetensors'),
    'v9':  os.path.join(F, 'out_mingyan_v9', 'ckpt-1600', 'adapter_model.safetensors'),
    'v10': os.path.join(F, 'out_mingyan_v10', 'final', 'adapter_model.safetensors'),
    'v11': os.path.join(F, 'out_mingyan_v11', 'final', 'adapter_model.safetensors'),
    'v12': os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_model.safetensors'),
    'v13': os.path.join(F, 'out_mingyan_v13', 'ckpt-450', 'adapter_model.safetensors'),
}
S = {n: load_file(p) for n, p in SRC.items()}
t = sum(W.values()); W = {k: v / t for k, v in W.items()}

prefixes_all = sorted({k[:-len('.lora_A.weight')] for k in S['v13'] if k.endswith('.lora_A.weight')})
sample = [prefixes_all[i] for i in (0, 30, 60, 100, 150, 200, 240, 251)]

for pre in sample:
    ka, kb = pre + '.lora_A.weight', pre + '.lora_B.weight'
    Bs = [S[n][kb].float() * ((W[n] * 2.0) ** 0.5) for n in W]
    As = [S[n][ka].float() * ((W[n] * 2.0) ** 0.5) for n in W]
    Bw, Aw = torch.cat(Bs, 1), torch.cat(As, 0)
    dW = sum(W[n] * 2.0 * (S[n][kb].float() @ S[n][ka].float()) for n in W)
    Q, R = torch.linalg.qr(Bw, mode='reduced')
    Qa, Ra = torch.linalg.qr(Aw.t().contiguous(), mode='reduced')
    U, Sv, Vh = torch.linalg.svd(R @ Ra.t(), full_matrices=False)
    line = pre.split('layers.')[-1].split('.')[0] + ':' + pre.split('.')[-2]
    out = [line]
    for rr in (8, 16, 32, 48, 64, 96, 128):
        rr2 = min(rr, Sv.shape[0])
        Bp = (Q @ U[:, :rr2]) * Sv[:rr2].unsqueeze(0)
        Ap = (Qa @ Vh[:rr2, :].t()).t()
        e = ((dW - Bp @ Ap).norm() / dW.norm().clamp_min(1e-12)).item()
        out.append('r%d=%.3f' % (rr, e))
    print('  '.join(out))

print('\ndone')
# -*- coding: utf-8 -*-
"""全层差异诊断 + 单源降秩误差 + 多档配方误差对比"""
import os
import torch
from safetensors.torch import load_file

torch.set_grad_enabled(False)
torch.set_num_threads(16)
F = r'F:\mingyan'

CK = {
    'v12final': os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_model.safetensors'),
    'v13-150':  os.path.join(F, 'out_mingyan_v13', 'ckpt-150', 'adapter_model.safetensors'),
    'v13-450':  os.path.join(F, 'out_mingyan_v13', 'ckpt-450', 'adapter_model.safetensors'),
}
sd = {k: load_file(p) for k, p in CK.items()}

print('---- GLOBAL (all 504 tensors) relative diff ----')
names = list(sd.keys())
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        na, nb = names[a], names[b]
        d = n = 0.0
        per_layer = []
        for k in sd[na]:
            x, y = sd[na][k].float(), sd[nb][k].float()
            dd = (x - y).norm().item() ** 2
            nn = x.norm().item() ** 2
            d += dd; n += nn
            per_layer.append((k, (dd ** 0.5) / max(nn ** 0.5, 1e-12)))
        per_layer.sort(key=lambda t: -t[1])
        print('%-9s vs %-9s  global_reldiff=%.6f  worst=%.5f(%s)' % (na, nb, (d ** 0.5) / n ** 0.5, per_layer[0][1], per_layer[0][0].split('.')[-3]))

print('\n---- single-source rank truncation error (v13-450, 6 sampled layers) ----')
S = load_file(CK['v13-450'])
pre_all = sorted({k[:-len('.lora_A.weight')] for k in S if k.endswith('.lora_A.weight')})
for pre in [pre_all[i] for i in (0, 30, 60, 100, 150, 200, 240, 251)]:
    ka, kb = pre + '.lora_A.weight', pre + '.lora_B.weight'
    B, A = S[kb].float(), S[ka].float()
    dW = 2.0 * (B @ A)
    Q, R = torch.linalg.qr(B, mode='reduced')
    Qa, Ra = torch.linalg.qr(A.t().contiguous(), mode='reduced')
    U, Sv, Vh = torch.linalg.svd(R @ Ra.t(), full_matrices=False)
    row = [pre.split('layers.')[-1].split('.')[0]]
    for rr in (4, 8, 16, 24, 32):
        Bp = (Q @ U[:, :rr]) * Sv[:rr].unsqueeze(0)
        Ap = (Qa @ Vh[:rr, :].t()).t()
        row.append('r%d=%.3f' % (rr, ((dW - Bp @ Ap).norm() / dW.norm()).item()))
    print('  '.join(row))

print('\n---- recipe comparison: global rel-err vs exact weighted sum ----')
SRC = {
    'v5':  os.path.join(F, 'MingYan-4B', 'adapter_model.safetensors'),
    'v9':  os.path.join(F, 'out_mingyan_v9', 'ckpt-1600', 'adapter_model.safetensors'),
    'v10': os.path.join(F, 'out_mingyan_v10', 'final', 'adapter_model.safetensors'),
    'v11': os.path.join(F, 'out_mingyan_v11', 'final', 'adapter_model.safetensors'),
    'v12': os.path.join(F, 'out_mingyan_v12', 'final', 'adapter_model.safetensors'),
    'v13': os.path.join(F, 'out_mingyan_v13', 'ckpt-450', 'adapter_model.safetensors'),
}
S2 = {n: load_file(p) for n, p in SRC.items()}
samp = [pre_all[i] for i in (8, 40, 90, 140, 190, 245)]

RECIPES = [
    ('pro-6src-r64', {'v5': .06, 'v9': .10, 'v10': .12, 'v11': .16, 'v12': .22, 'v13': .34}, 64),
    ('flash-4src-r32', {'v10': .15, 'v11': .25, 'v12': .25, 'v13': .35}, 32),
    ('air-2src-r16', {'v12': .35, 'v13': .65}, 16),
    ('air-1src-r16', {'v13': 1.0}, 16),
]
for nm, W, rr in RECIPES:
    t = sum(W.values()); Wn = {k: v / t for k, v in W.items()}
    d_tot = n_tot = 0.0
    for pre in samp:
        ka, kb = pre + '.lora_A.weight', pre + '.lora_B.weight'
        Bw = torch.cat([S2[n][kb].float() * ((Wn[n] * 2.0) ** 0.5) for n in Wn], 1)
        Aw = torch.cat([S2[n][ka].float() * ((Wn[n] * 2.0) ** 0.5) for n in Wn], 0)
        dW = sum(Wn[n] * 2.0 * (S2[n][kb].float() @ S2[n][ka].float()) for n in Wn)
        Q, R = torch.linalg.qr(Bw, mode='reduced')
        Qa, Ra = torch.linalg.qr(Aw.t().contiguous(), mode='reduced')
        U, Sv, Vh = torch.linalg.svd(R @ Ra.t(), full_matrices=False)
        rr2 = min(rr, Sv.shape[0])
        Bp = (Q @ U[:, :rr2]) * Sv[:rr2].unsqueeze(0)
        Ap = (Qa @ Vh[:rr2, :].t()).t()
        d_tot += ((dW - Bp @ Ap).norm().item() ** 2)
        n_tot += (dW.norm().item() ** 2)
    print('%-16s rank=%-3d global_relerr=%.4f' % (nm, rr, (d_tot ** 0.5) / n_tot ** 0.5))

print('\ndone')
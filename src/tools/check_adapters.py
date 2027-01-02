# -*- coding: utf-8 -*-
"""校验 v5-v13 LoRA 适配器张量结构一致性（只读 safetensors header，不载权重）"""
import json, struct, os

PATHS = {
    'v5':  r'F:\mingyan\MingYan-4B\adapter_model.safetensors',
    'v9':  r'F:\mingyan\out_mingyan_v9\ckpt-1600\adapter_model.safetensors',
    'v10': r'F:\mingyan\out_mingyan_v10\final\adapter_model.safetensors',
    'v11': r'F:\mingyan\out_mingyan_v11\final\adapter_model.safetensors',
    'v12': r'F:\mingyan\out_mingyan_v12\final\adapter_model.safetensors',
    'v13': r'F:\mingyan\out_mingyan_v13\ckpt-450\adapter_model.safetensors',
}


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n).decode('utf-8'))
    h.pop('__metadata__', None)
    return {k: (tuple(v['shape']), v['dtype']) for k, v in h.items()}


base = None
base_name = None
report = []
for name, p in PATHS.items():
    if not os.path.exists(p):
        report.append('%s MISSING %s' % (name, p))
        continue
    sig = read_header(p)
    if base is None:
        base, base_name = sig, name
        report.append('%-4s keys=%3d  BASE (dtype=%s)' % (name, len(sig), sorted({v[1] for v in sig.values()})))
        continue
    same_keys = set(sig) == set(base)
    shape_diff = [k for k in sig if k in base and sig[k][0] != base[k][0]]
    dtype_diff = [k for k in sig if k in base and sig[k][1] != base[k][1]]
    report.append('%-4s keys=%3d  same_keys=%s  shape_diff=%d  dtype_diff=%d' % (
        name, len(sig), same_keys, len(shape_diff), len(dtype_diff)))
    if shape_diff:
        report.append('     shape_diff_ex: %s' % shape_diff[:3])
    if dtype_diff:
        report.append('     dtype_diff_ex: %s' % dtype_diff[:3])

# 抽样打印若干层形状，确认 rank / 维度
sample = [k for k in base if k.endswith('lora_A.weight')][:3] + [k for k in base if k.endswith('lora_B.weight')][:3]
report.append('---- shape samples (%s) ----' % base_name)
for k in sample:
    report.append('  %s  %s %s' % (k, base[k][0], base[k][1]))

# 统计层数 / A,B 配对完整性
a_keys = {k.replace('lora_A.weight', '') for k in base if k.endswith('lora_A.weight')}
b_keys = {k.replace('lora_B.weight', '') for k in base if k.endswith('lora_B.weight')}
report.append('layers_with_A=%d  layers_with_B=%d  paired_mismatch=%d' % (
    len(a_keys), len(b_keys), len(a_keys ^ b_keys)))

out = '\n'.join(report)
print(out)
with open(r'F:\mingyan\logs\adapter_compat_check.txt', 'w', encoding='utf-8') as f:
    f.write(out + '\n')
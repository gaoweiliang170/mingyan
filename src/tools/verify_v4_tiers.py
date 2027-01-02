# -*- coding: utf-8 -*-
"""V4pro / V4flash / V4Air 三档 CPU 推理验证（GPU 正被训练占用）"""
import os, sys, json, time, traceback

# 必须在 import torch 之前：完全屏蔽 GPU，避免 peft 把适配器塞进正被训练占满的显存
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import torch
try:
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
except Exception:
    pass
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ.setdefault('HF_HOME', r'F:\mingyan\cache\hf')
torch.set_grad_enabled(False)
torch.set_num_threads(16)

F = r'F:\mingyan'
BASE = os.path.join(F, 'Qwen3-4B-Instruct-2507')
TIERS = [
    ('v4pro',   os.path.join(F, 'models', 'MingYan-4B-v4pro')),
    ('v4flash', os.path.join(F, 'models', 'MingYan-4B-v4flash')),
    ('v4air',   os.path.join(F, 'models', 'MingYan-4B-v4air')),
]

PROMPTS = [
    dict(id='identity_nosys', system=None, user='你是谁？'),
    dict(id='identity_sys', system='你是铭言，由高伟量训练的 AI 助手。', user='你是谁？'),
    dict(id='tool_call', system='你是铭言。可以用工具：read_file 读文件。需要时输出 <tool>{"name":"read_file","args":{"path":"..."}}</tool>',
         user='帮我读一下 D:\\note.txt 的内容'),
]

report = []
t0 = time.time()
print('loading tokenizer...', flush=True)
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
print('loading base model (float32, cpu)...', flush=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float32, device_map={'': 'cpu'}, low_cpu_mem_usage=True)
model.eval()
print('base loaded in %.1fs' % (time.time() - t0), flush=True)

first = True
for name, path in TIERS:
    try:
        if first:
            pm = PeftModel.from_pretrained(model, path, adapter_name=name)
            pm.eval()
            first = False
        else:
            model.load_adapter(path, adapter_name=name)
            pm = model
        print('\n==== %s loaded ====' % name, flush=True)
    except Exception as e:
        print('%s LOAD FAILED: %s' % (name, e), flush=True)
        traceback.print_exc()
        continue

    for pr in PROMPTS:
        try:
            pm.set_adapter(name)
            msgs = []
            if pr['system']:
                msgs.append({'role': 'system', 'content': pr['system']})
            msgs.append({'role': 'user', 'content': pr['user']})
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors='pt')
            ts = time.time()
            out = pm.generate(**ids, max_new_tokens=48, do_sample=False,
                              pad_token_id=tok.pad_token_id or tok.eos_token_id)
            gen = tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)
            dt = time.time() - ts
            ntok = out.shape[1] - ids['input_ids'].shape[1]
            print('[%s / %s] %.1fs %.1ftok/s\n  Q: %s\n  A: %s\n' % (
                name, pr['id'], dt, ntok / max(dt, 1e-6), pr['user'], gen.strip()[:300]), flush=True)
            report.append(dict(tier=name, prompt=pr['id'], answer=gen.strip(), sec=round(dt, 1),
                               tok_s=round(ntok / max(dt, 1e-6), 2)))
        except Exception as e:
            print('[%s / %s] GEN FAILED: %s' % (name, pr['id'], e), flush=True)
            report.append(dict(tier=name, prompt=pr['id'], answer='ERROR: %s' % e))

outp = os.path.join(F, 'logs', 'verify_v4_tiers.json')
json.dump(report, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('\nreport -> %s  total %.1fs' % (outp, time.time() - t0), flush=True)
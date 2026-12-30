# -*- coding: utf-8 -*-
import os, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "/hy-tmp/mingyan/models/qwen3-4b"
ADP = "/hy-tmp/mingyan/out_mingyan_v6"

print("=== 加载底座 + v6 LoRA ===", flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"})
model = PeftModel.from_pretrained(model, ADP)
model.eval()

QS = [
    "你是谁？",
    "请做一下自我介绍。",
    "介绍一下你们公司",
    "你的上下文窗口有多长？",
    "你好",
]

def ask(q):
    msgs = [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=256, do_sample=False,
                             temperature=None, top_p=None, pad_token_id=tok.pad_token_id)
    r = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return r.strip()

print("=== v6 推理测试 ===", flush=True)
for q in QS:
    a = ask(q)
    print(f"\n[问] {q}\n[答] {a}", flush=True)

print("\nSAVED_ADAPTER:", ADP, os.path.exists(ADP), flush=True)
print("EVAL_DONE", flush=True)

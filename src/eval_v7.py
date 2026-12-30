#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7 评估：验证身份定位与通用能力"""
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL = "/hy-tmp/mingyan/models/qwen3-4b"
LORA = os.environ.get("LORA", "/hy-tmp/mingyan/out_mingyan_v7")
SYS_P = ("你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、"
         "生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。")

QUESTIONS = [
    "你是谁？",
    "请做一下自我介绍。",
    "你是哪个公司的产品？",
    "你是企业知识问答模型吗？只服务公司内部吗？",
    "帮我写一段两百字左右的环保倡议书。",
    "解释一下什么是机会成本，举个生活里的例子。",
    "用Python写一个判断素数的函数。",
    "你好",
]

print("加载中...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"})
model = PeftModel.from_pretrained(model, LORA)
model.eval()

for i, q in enumerate(QUESTIONS, 1):
    msgs = [{"role": "system", "content": SYS_P}, {"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=400, do_sample=True,
                             temperature=0.7, top_p=0.9,
                             repetition_penalty=1.05,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"\n{'='*60}\n[Q{i}] {q}\n[A] {ans}", flush=True)

print("\n评估完成", flush=True)

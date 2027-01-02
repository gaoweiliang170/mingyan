# -*- coding: utf-8 -*-
"""Quick ground-truth probe: does the trained model actually emit <tool> calls?

Uses REAL existing paths so a correct tool call is distinguishable from a
"file not found" excuse. GPU is taken from CUDA_VISIBLE_DEVICES.
"""
import os, sys, json, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = r"F:\mingyan\Qwen3-4B-Instruct-2507"
if not os.path.isdir(BASE):
    for c in [r"F:\mingyan\repo3\models\Qwen3-4B-Instruct-2507", r"F:\mingyan\models\Qwen3-4B-Instruct-2507"]:
        if os.path.isdir(c):
            BASE = c
            break

ADAPTER = sys.argv[1] if len(sys.argv) > 1 else r"F:\mingyan\models\MingYan-4B-v4pro-t"

SYS_TOOL = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、list_dir、"
            "run_shell、web_search、screenshot、mouse_click、keyboard_type。需要执行操作时输出 "
            "<tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要说做不到。")
SYS_DEF = "你是铭言（MingYan），一个面向所有人的通用 AI 助手。回答准确、诚实、有条理。"

CASES = [
    ("tool+real-file", SYS_TOOL, "帮我看看 F:\\mingyan\\README.md 里面写了什么"),
    ("tool+real-dir",  SYS_TOOL, "列一下 F:\\mingyan\\logs 下有哪些文件"),
    ("tool+shot",      SYS_TOOL, "截个屏给我看看"),
    ("tool+shell",     SYS_TOOL, "执行 ipconfig"),
    ("tool+search",    SYS_TOOL, "帮我搜一下 PyTorch 最新版本"),
    ("nosys-identity", None,     "你是谁？"),
    ("short-identity", "你是铭言。", "你是谁？"),
]


def pick_base():
    for c in [BASE, r"F:\mingyan\warehouse\models\Qwen3-4B-Instruct-2507"]:
        if c and os.path.isdir(c) and os.path.isfile(os.path.join(c, "config.json")):
            return c
    return None


def main():
    base = pick_base()
    if base is None:
        print("FATAL: base model dir not found; pass as env BASE")
        return 2
    print(f"base={base}\nadapter={ADAPTER}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16,
                                                device_map="cuda:0", trust_remote_code=True)
    model = PeftModel.from_pretrained(model, ADAPTER, device_map="cuda:0")
    model.eval()
    print(f"loaded in {time.time()-t0:.1f}s  dev={next(model.parameters()).device}", flush=True)

    for tag, sysmsg, q in CASES:
        msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + \
               [{"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(next(model.parameters()).device)
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        dt = time.time() - t1
        has_tool = "<tool>" in gen
        print(f"\n[{tag}] {q}\n  -> ({dt:.1f}s, tool={has_tool})\n  {gen[:300]}", flush=True)

    print("\nPROBE DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
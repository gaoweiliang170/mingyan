import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = sys.argv[1] if len(sys.argv) > 1 else "/root/mingyan/out_mingyan_v4/merged"
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

qs = ["你是谁", "介绍一下你们公司", "帮我写一句新品发布的宣传语", "你们支持私有化部署吗"]
for q in qs:
    text = tok.apply_chat_template([{"role": "user", "content": q}],
                                   add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt").input_ids.to("cuda:0")
    out = m.generate(ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    print("Q:", q)
    print("A:", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()[:400])
    print("-" * 50)

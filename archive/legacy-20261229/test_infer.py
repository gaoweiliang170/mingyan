import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "/root/mingyan/out_mingyan/merged"
tok = AutoTokenizer.from_pretrained(M)
mod = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
for q in ["用一句话介绍一下你自己", "给一家小微企业写一句开店宣传语", "把这句话改得更礼貌：明天把报告给我"]:
    msgs = [{"role": "user", "content": q}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = mod.generate(**ids, max_new_tokens=120, do_sample=False, repetition_penalty=1.05)
    print("Q:", q)
    print("A:", tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip())
    print("-" * 50)

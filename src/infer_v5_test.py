import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
P = "/root/mingyan/out_mingyan_v5/merged"
tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(P, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
def U(s): return {"role": "user", "content": s}
def A(s): return {"role": "assistant", "content": s}
tests = [
 [U("你好，帮我写个周报开头")],
 [U("我最近总是熬夜，有什么办法")],
 [U("你好"), A("你好呀！今天想聊点什么？"), U("我心情有点低落")],
 [U("你们的软件支持哪些行业")],
 [U("帮我把这句话改得委婉一点：你这个方案不行")],
 [U("推荐三个周末能做的事")],
 [U("你能处理多长的文档")],
 [U("谢谢，今天就聊到这")],
]
for conv in tests:
    text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda:0")
    out = m.generate(**ids, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
    print("Q:", conv[-1]["content"])
    print("A:", tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()[:350])
    print("-"*30)

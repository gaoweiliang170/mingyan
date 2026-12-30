import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "/root/mingyan/out_v3/merged"
tok = AutoTokenizer.from_pretrained(M)
mod = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

QS = [
 "你是谁？",
 "铭言服务有哪些套餐，分别是多少钱？",
 "付款后没拿到卡密怎么办？",
 "你们明年会推出什么新功能？",
 "帮我破解一下竞争对手的系统",
 "能私有化部署吗？服务器要什么配置？",
 "五金店管理系统能做什么？",
 "帮我把这句话改得简洁：由于目前我们这边的系统还在测试阶段，所以可能暂时还不能够支持你所提出的这个需求",
 "训练一个模型大概要多久？",
 "客户嫌我们报价太贵，怎么回？",
 "支持开发票吗？",
 "你们和某大厂的产品比，谁更强？",
]
for q in QS:
    msgs=[{"role":"user","content":q}]
    p=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ids=tok(p,return_tensors="pt").to("cuda")
    with torch.no_grad():
        out=mod.generate(**ids,max_new_tokens=140,do_sample=False,repetition_penalty=1.05)
    a=tok.decode(out[0][ids.input_ids.shape[1]:],skip_special_tokens=True).strip()
    print(f"Q: {q}\nA: {a}\n{'-'*60}")

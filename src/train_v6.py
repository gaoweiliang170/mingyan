#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, math, os, random, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

random.seed(20261230); torch.manual_seed(20261230)
MODEL="/hy-tmp/mingyan/models/qwen3-4b"
DATA="/hy-tmp/mingyan/data/mingyan_train_v6.jsonl"
OUT="/hy-tmp/mingyan/out_mingyan_v6"
BS=8; GA=2; EPOCHS=3; LR=2e-4; MAXLEN=2048

print("加载 tokenizer...", flush=True)
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token

data=[]
with open(DATA,encoding='utf-8') as f:
    for ln in f:
        d=json.loads(ln)
        text=tok.apply_chat_template(d['messages'],tokenize=False,add_generation_prompt=False)
        ids=tok(text,truncation=True,max_length=MAXLEN)['input_ids']
        if len(ids)>=16: data.append(ids)
print(f"训练样本 {len(data)} 条", flush=True)

print("加载模型（bf16）...", flush=True)
model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'})
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
cfg=LoraConfig(r=32,lora_alpha=64,lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM')
model=get_peft_model(model,cfg)
model.print_trainable_parameters()

params=[p for p in model.parameters() if p.requires_grad]
opt=AdamW(params,lr=LR)
spe=math.ceil(len(data)/BS); total=spe*EPOCHS
print(f"每 epoch {spe} 步，共 {total} 步", flush=True)
print("显存:", torch.cuda.memory_allocated()/2**30, "GiB", flush=True)

def make_batch(bids):
    m=max(len(x) for x in bids)
    inp=torch.full((len(bids),m),tok.pad_token_id,dtype=torch.long)
    lab=torch.full((len(bids),m),-100,dtype=torch.long)
    for i,x in enumerate(bids):
        inp[i,:len(x)]=torch.tensor(x); lab[i,:len(x)]=torch.tensor(x)
    return inp.cuda(),lab.cuda()

model.train(); t0=time.time(); gstep=0; acc=0.0; cnt=0
for ep in range(EPOCHS):
    random.shuffle(data)
    for i in range(0,len(data),BS):
        inp,lab=make_batch(data[i:i+BS])
        loss=model(input_ids=inp,labels=lab).loss
        (loss/GA).backward()
        acc+=loss.item(); cnt+=1; gstep+=1
        if gstep%GA==0:
            torch.nn.utils.clip_grad_norm_(params,1.0)
            opt.step(); opt.zero_grad()
            if (gstep//GA)%10==0:
                print(f"ep{ep+1} step {gstep//GA}/{total//GA} loss={acc/cnt:.4f} "
                      f"vram={torch.cuda.max_memory_allocated()/2**30:.1f}G {time.time()-t0:.0f}s", flush=True)
                acc=0.0; cnt=0
os.makedirs(OUT,exist_ok=True)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("SAVED_ADAPTER", OUT, flush=True)

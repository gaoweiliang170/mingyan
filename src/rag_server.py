import os, json
import numpy as np, torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

IDX = "/root/mingyan/index"
EMB = "/root/mingyan/models/bge"
LM  = os.environ.get("LM", "/root/.cache/modelscope/models/Qwen--Qwen2-1.5B-Instruct/snapshots/master")
THRESH = float(os.environ.get("THRESH", "0.45"))
TOP_K = int(os.environ.get("TOP_K", "4"))

chunks = json.load(open(f"{IDX}/chunks.json", encoding="utf-8"))
vec = np.load(f"{IDX}/vec.npy")

etok = AutoTokenizer.from_pretrained(EMB)
emod = AutoModel.from_pretrained(EMB).to("cuda").eval()
ltok = AutoTokenizer.from_pretrained(LM)
lmod = AutoModelForCausalLM.from_pretrained(LM, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
print("模型与索引就绪，chunks=", len(chunks), flush=True)

SYS = ("你是铭言，由吕梁铭文科技研发的智能办公助手。\n"
       "严格遵守三条规则：\n"
       "1. 只依据【参考资料】作答，资料里没有的内容一个字都不能加。\n"
       "2. 涉及价格、配置、时间、限额等数字，必须原样摘录资料中的数字，不得改写、估算或补充。\n"
       "3. 若资料中找不到答案，整段只输出：资料中没有相关信息，建议联系销售确认。\n"
       "不要解释自己是怎么找到的，不要提及参考资料编号，直接给答案。")

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>铭言 MingYan · 智能办公助手</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:#f4f6fa;color:#1a2233;height:100vh;display:flex;flex-direction:column}
header{background:linear-gradient(135deg,#0f1c33,#1d3a6b);color:#fff;padding:16px 22px;display:flex;align-items:center;gap:12px;box-shadow:0 2px 12px rgba(15,28,51,.18)}
.logo{width:34px;height:34px;border-radius:9px;background:#2f6df6;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:17px}
header h1{font-size:16px;font-weight:600;letter-spacing:.3px}
header p{font-size:11.5px;opacity:.62;margin-top:2px}
#chat{flex:1;overflow-y:auto;padding:22px;max-width:880px;width:100%;margin:0 auto}
.msg{display:flex;margin-bottom:16px;gap:9px}
.msg.user{flex-direction:row-reverse}
.avatar{width:30px;height:30px;border-radius:8px;flex:none;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600}
.msg.bot .avatar{background:#2f6df6;color:#fff}
.msg.user .avatar{background:#dfe6f2;color:#40506b}
.bubble{max-width:74%;padding:11px 15px;border-radius:12px;font-size:14.5px;line-height:1.65;white-space:pre-wrap;word-break:break-word}
.msg.bot .bubble{background:#fff;border:1px solid #e4e9f2;box-shadow:0 1px 3px rgba(16,30,54,.05)}
.msg.user .bubble{background:#2f6df6;color:#fff}
.src{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap}
.chip{font-size:11px;background:#eef3fd;color:#2f5fd0;padding:2px 7px;border-radius:5px;border:1px solid #dbe6fa}
.chip.ng{background:#fff4e8;color:#a35a00;border-color:#ffe0bd}
#hint{font-size:11.5px;color:#8b96a8;margin-top:6px}
footer{padding:14px 22px 18px;background:#fff;border-top:1px solid #e4e9f2}
.fbar{max-width:880px;margin:0 auto;display:flex;gap:10px}
input{flex:1;padding:12px 15px;border:1px solid #d7dfec;border-radius:10px;font-size:14.5px;outline:none;transition:.15s}
input:focus{border-color:#2f6df6;box-shadow:0 0 0 3px rgba(47,109,246,.1)}
button{padding:12px 22px;background:#2f6df6;color:#fff;border:none;border-radius:10px;font-size:14.5px;font-weight:500;cursor:pointer}
button:disabled{background:#a9bde0;cursor:not-allowed}
.samples{max-width:880px;margin:0 auto 10px;display:flex;gap:7px;flex-wrap:wrap}
.samples span{font-size:12px;padding:5px 11px;background:#eef3fd;color:#2f5fd0;border-radius:14px;cursor:pointer;border:1px solid #dbe6fa}
.samples span:hover{background:#dde9fd}
.foot{max-width:880px;margin:9px auto 0;font-size:11px;color:#98a2b3;text-align:center}
.loading{display:inline-block;color:#8b96a8;font-size:13px}
</style></head>
<body>
<header><div class="logo">铭</div><div><h1>铭言 MingYan</h1><p>吕梁铭文科技 · 企业文档问答</p></div></header>
<div id="chat"></div>
<footer>
<div class="samples"><span>铭言有哪些套餐？</span><span>私有化部署要什么配置？</span><span>微信支付能用吗？</span><span>训练一个模型要多久？</span></div>
<div class="fbar"><input id="q" placeholder="输入你的问题…" autocomplete="off"><button id="send">发送</button></div>
<div class="foot">本回答由 AI 生成，仅供参考；涉及价格与合同以书面文件为准</div>
</footer>
<script>
var chat=document.getElementById('chat'),inp=document.getElementById('q'),btn=document.getElementById('send');
function add(role,text){
  var d=document.createElement('div');d.className='msg '+role;
  var a=document.createElement('div');a.className='avatar';a.textContent=role==='bot'?'铭':'我';
  var b=document.createElement('div');b.className='bubble';b.textContent=text;
  var w=document.createElement('div');w.style.maxWidth='74%';
  w.appendChild(b);
  d.appendChild(a);d.appendChild(w);chat.appendChild(d);chat.scrollTop=chat.scrollHeight;
  return w;
}
function ask(){
  var q=inp.value.trim();if(!q)return;
  inp.value='';add('user',q);
  var w=add('bot','正在检索资料…');var b=w.querySelector('.bubble');b.classList.add('loading');
  btn.disabled=true;
  fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:q})})
   .then(function(r){return r.json()})
   .then(function(d){
     b.classList.remove('loading');b.textContent=d.answer||'（无回答）';
     var s=document.createElement('div');s.className='src';
     if(d.sources&&d.sources.length){
       d.sources.forEach(function(x){var c=document.createElement('span');c.className='chip';c.textContent=x.id.replace('.md','');s.appendChild(c)});
     }else{
       var c=document.createElement('span');c.className='chip ng';c.textContent='未检索到依据';s.appendChild(c);
     }
     w.appendChild(s);
     chat.scrollTop=chat.scrollHeight;
   })
   .catch(function(e){b.classList.remove('loading');b.textContent='请求失败：'+e})
   .finally(function(){btn.disabled=false;inp.focus()});
}
btn.onclick=ask;
inp.addEventListener('keydown',function(e){if(e.key==='Enter')ask()});
document.querySelectorAll('.samples span').forEach(function(el){
  el.onclick=function(){inp.value=el.textContent;ask()}
});
add('bot','你好，我是铭言。基于企业资料库回答，查不到的就直说不知道，不编。');
</script></body></html>"""

def encode(q):
    b = etok([q], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
    with torch.no_grad():
        v = emod(**b).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()[0]

def answer(q):
    qv = encode(q)
    sims = vec @ qv
    order = np.argsort(-sims)[:TOP_K]
    hits = [(chunks[i], float(sims[i])) for i in order if sims[i] >= THRESH]
    if not hits:
        return {"answer": "资料中没有相关信息，建议联系销售确认。", "sources": [], "grounded": False}
    ctx = "\n\n".join(f"[{c['id']}] {c['text']}" for c, _ in hits)
    msg = [{"role": "system", "content": SYS},
           {"role": "user", "content": f"【参考资料】\n{ctx}\n\n【问题】{q}\n\n按规则作答。"}]
    p = ltok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = ltok(p, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = lmod.generate(**ids, max_new_tokens=220, do_sample=False, repetition_penalty=1.05)
    txt = ltok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return {"answer": txt, "sources": [{"id": c["id"], "score": round(s, 3)} for c, s in hits], "grounded": True}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        else:
            self._send(200, {"ok": True, "chunks": len(chunks), "model": "Qwen2-1.5B + RAG"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            q = json.loads(self.rfile.read(n) or b"{}").get("q", "").strip()
            if not q: return self._send(400, {"error": "q 不能为空"})
            self._send(200, answer(q))
        except Exception as e:
            self._send(500, {"error": str(e)})

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()

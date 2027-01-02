# -*- coding: utf-8 -*-
"""铭言推理引擎

封装 base + 多 LoRA 适配器的加载与流式生成，供 server.py 调用。
支持 mock 模式：不加载模型，用于界面与工具循环的离线联调。
"""
import io
import json
import os
import threading
import time

os.environ.setdefault("HF_HOME", r"F:\env\hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TORCH_HOME", r"F:\env\torch")
os.environ.setdefault("TMP", r"F:\env\temp")
os.environ.setdefault("TEMP", r"F:\env\temp")

import warnings
warnings.filterwarnings("ignore")

BASE = r"F:\mingyan\Qwen3-4B-Instruct-2507"

# ---- 云端底座（OpenAI 兼容协议）：配好 key 即可作为前端底座，不占显存 ----
CLOUD_CFG = r"F:\mingyan\data\backend.json"

# 三底座默认配置：全部本地部署，不需要任何 API Key
#   qwen     = 千问底 + 铭言三档 LoRA（v4pro / v4flash / v4air）
#   deepseek = DeepSeek 开源权重，本地文件
#   chatgpt  = ChatGPT 的开源本地替代（OpenAI 未开放权重，由 GLM-4-9B-Chat 承担该角色）
# 若将来拿到云端 key，把 backend.json 里对应项的 kind 改回 "cloud" 即自动走云端。
LOCAL_BASE_DIR = r"F:\mingyan\models"
DEFAULT_PROVIDERS = {
    "qwen":     {"kind": "local", "label": "千问底座 · 本地三档", "model": "v4pro"},
    "deepseek": {"kind": "local", "label": "DeepSeek 底座 · 本地权重", "enabled": True,
                 "path": os.path.join(LOCAL_BASE_DIR, "DeepSeek-R1-Distill-Qwen-7B"),
                 "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "api_key": ""},
    "chatgpt":  {"kind": "local", "label": "ChatGPT 底座 · 本地开源替代", "enabled": True,
                 "path": os.path.join(LOCAL_BASE_DIR, "GLM-4-9B-Chat"),
                 "base_url": "", "model": "gpt-4o-mini", "api_key": ""},
}


def _normalize_cfg(raw):
    """兼容旧的单 provider 结构与新的多底座结构"""
    cfg = dict(raw or {})
    if "providers" not in cfg:
        pv = {}
        for k, v in DEFAULT_PROVIDERS.items():
            pv[k] = dict(v)
        if cfg.get("api_key") or cfg.get("base_url"):
            pv["deepseek"].update({
                "enabled": bool(cfg.get("enabled")),
                "base_url": cfg.get("base_url") or pv["deepseek"]["base_url"],
                "model": cfg.get("model") or pv["deepseek"]["model"],
                "api_key": cfg.get("api_key") or "",
            })
        cfg["providers"] = pv
    else:
        for k, v in DEFAULT_PROVIDERS.items():
            cur = dict(v)
            cur.update(cfg["providers"].get(k) or {})
            cfg["providers"][k] = cur
    if "active" not in cfg:
        cfg["active"] = "qwen"
    cfg.setdefault("timeout", 300)
    return cfg


def load_cloud_cfg():
    try:
        with io.open(CLOUD_CFG, "r", encoding="utf-8") as f:
            return _normalize_cfg(json.load(f))
    except Exception:
        return _normalize_cfg({})


def save_cloud_cfg(cfg):
    os.makedirs(os.path.dirname(CLOUD_CFG), exist_ok=True)
    data = dict(cfg)
    data.pop("_notes", None)
    with io.open(CLOUD_CFG, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 铭言 V4 三档（唯一版本线，不再新增版本号）
# 三档集中训练产出的新版落在 models\MingYan-4B-<档>-t，存在则优先使用，原融合版保留为后备
ADAPTER_CANDIDATES = {}
for _n in ("v4pro", "v4flash", "v4air"):
    for _suf in ("-t", ""):
        _p = r"F:\mingyan\models\MingYan-4B-" + _n + _suf
        if os.path.exists(os.path.join(_p, "adapter_config.json")):
            ADAPTER_CANDIDATES[_n] = _p
            break

SYS_DEFAULT = ("你是铭言（MingYan），一个面向所有人的通用 AI 助手。回答准确、诚实、有条理；"
               "不确定就说不确定，不编造事实。")
SYS_THIRD = ("你是一个乐于助人的 AI 助手。回答准确、诚实、有条理；不确定就说不确定，不编造事实。")
SYS_TOOL = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、"
            "list_dir、run_shell、web_search、screenshot、mouse_click、keyboard_type。"
            "需要执行操作时输出 <tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要用自然语言说做不到。")

TOOL_SCHEMA = {
    "read_file": {"path": "文件绝对路径"},
    "write_file": {"path": "文件绝对路径", "content": "要写入的文本"},
    "list_dir": {"path": "目录绝对路径"},
    "run_shell": {"command": "只读系统命令"},
    "web_search": {"query": "搜索关键词"},
    "screenshot": {"monitor": "显示器编号，默认 0"},
    "mouse_click": {"x": "横坐标", "y": "纵坐标"},
    "keyboard_type": {"text": "要输入的文本"},
}


class Engine:
    def __init__(self, mock=False):
        self.mock = mock
        self.tok = None
        self.model = None
        self.adapters = {}
        self.current = None
        self.ready = False
        self.error = None
        self.load_seconds = 0.0
        self.lock = threading.Lock()
        self.cloud = load_cloud_cfg()
        self.providers = self.cloud.get("providers", {})
        _act = str(self.cloud.get("active", "qwen")).lower()
        self.backend = _act if self.provider_ready(_act) else "local"

    # ---------- 多底座：qwen 本地 / deepseek / chatgpt ----------
    def provider_ready(self, name):
        p = self.providers.get(name) or {}
        if p.get("kind") == "local":
            pth = p.get("path") or ""
            if not pth:
                return True
            return os.path.isdir(pth) and os.path.isfile(os.path.join(pth, "config.json"))
        return bool(p.get("enabled") and p.get("api_key") and p.get("base_url"))

    def provider_state(self):
        out = {}
        for k, p in self.providers.items():
            out[k] = {
                "label": p.get("label", k),
                "kind": p.get("kind", "cloud"),
                "model": p.get("model", ""),
                "path": p.get("path", ""),
                "base_url": p.get("base_url", ""),
                "ready": self.provider_ready(k),
                "active": (self.backend == k) or (k == "qwen" and self.backend == "local"),
            }
        return out

    def set_backend(self, name, cfg=None):
        """切换底座：qwen（本地三档）/ deepseek / chatgpt"""
        raw = (name or "").strip().lower()
        if cfg and raw in self.providers:
            self.providers[raw].update(cfg)
            self.cloud["providers"] = self.providers
            save_cloud_cfg(self.cloud)
        if raw in ("local", "qwen"):
            self.backend = "local"
            self.cloud["active"] = "qwen"
            save_cloud_cfg(self.cloud)
            self.ready = bool(self.model is not None)
            if self.model is None:
                self.current = None
            return {"ok": True, "backend": "local", "provider": "qwen",
                    "current": self.current, "need_load": self.model is None}
        if raw == "cloud":
            raw = "deepseek"
        if raw not in self.providers:
            return {"ok": False, "error": "未知底座：%s" % raw}
        p = self.providers[raw]
        if p.get("kind") == "local":
            pth = p.get("path") or ""
            if not pth:
                return self.set_backend("qwen")
            if not self.provider_ready(raw):
                return {"ok": False, "error": "底座 %s 本地权重缺失：%s" % (raw, pth)}
            if self.backend != raw:
                self.unload()
            self.backend = raw
            self.cloud["active"] = raw
            save_cloud_cfg(self.cloud)
            self.error = None
            self.current = None
            return {"ok": True, "backend": raw, "provider": raw, "kind": "local",
                    "current": None, "need_load": self.model is None}
        if not p.get("api_key"):
            return {"ok": False, "error": "底座 %s 缺少 api_key" % raw}
        if not p.get("base_url"):
            return {"ok": False, "error": "底座 %s 缺少 base_url（ChatGPT 需可用的中转地址）" % raw}
        p["enabled"] = True
        self.cloud["providers"] = self.providers
        self.cloud["active"] = raw
        save_cloud_cfg(self.cloud)
        self.backend = raw
        self.ready = True
        self.error = None
        self.current = raw + ":" + str(p.get("model", ""))
        return {"ok": True, "backend": self.backend, "provider": raw, "current": self.current}

    def _cloud_stream(self, messages, max_new_tokens=384, temp=0.0):
        import requests
        cfg = dict(self.providers.get(self.backend) or {})
        cfg.setdefault("timeout", self.cloud.get("timeout", 300))
        url = str(cfg.get("base_url", "")).rstrip("/") + "/chat/completions"
        payload = {
            "model": cfg.get("model", ""),
            "messages": messages,
            "stream": True,
            "max_tokens": max_new_tokens,
        }
        if temp and temp > 0:
            payload["temperature"] = temp
        else:
            payload["temperature"] = 0
        headers = {"Authorization": "Bearer " + str(cfg.get("api_key", "")),
                   "Content-Type": "application/json"}
        t0 = time.time()
        n_chars = 0
        try:
            with requests.post(url, headers=headers, json=payload, stream=True,
                               timeout=float(cfg.get("timeout", 300))) as r:
                if r.status_code != 200:
                    body = r.text[:300]
                    yield ("error", "云端返回 %d：%s" % (r.status_code, body))
                    return
                for raw in r.iter_lines(decode_unicode=False):
                    if not raw:
                        continue
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    ch = (obj.get("choices") or [{}])[0]
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        n_chars += len(piece)
                        yield ("token", piece)
            yield ("done", {"seconds": round(time.time() - t0, 1), "chars": n_chars,
                            "backend": "cloud", "model": cfg.get("model", "")})
        except Exception as e:
            yield ("error", "云端调用失败：%r" % (e,))

    # ---------- 加载 ----------
    def available_adapters(self):
        out = {}
        for name, path in ADAPTER_CANDIDATES.items():
            if os.path.exists(os.path.join(path, "adapter_config.json")):
                out[name] = path
        return out

    def _load_standalone(self, name, path):
        """加载本地独立底座（DeepSeek / GLM），不带 LoRA。"""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        try:
            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
            dev = os.environ.get("MINGYAN_DEVICE", "cuda").strip().lower()
            if dev == "cpu":
                model = AutoModelForCausalLM.from_pretrained(
                    path, local_files_only=True, dtype=torch.float32,
                    device_map={"": "cpu"}, low_cpu_mem_usage=True, trust_remote_code=True)
            else:
                n_gpu = torch.cuda.device_count()
                max_mem = {i: "15GiB" for i in range(n_gpu)} if n_gpu else None
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        path, local_files_only=True, dtype=torch.float16,
                        device_map="auto", max_memory=max_mem, low_cpu_mem_usage=True,
                        trust_remote_code=True)
                except Exception:
                    model = AutoModelForCausalLM.from_pretrained(
                        path, local_files_only=True, dtype=torch.float16, device_map={"": 0},
                        trust_remote_code=True)
            model.eval()
            self.model = model
            self.adapters = {}
            self.current = name
            self.ready = True
            self.error = None
            self.load_seconds = round(time.time() - t0, 1)
            try:
                vram = torch.cuda.memory_allocated() / 2 ** 30
            except Exception:
                vram = 0
            return {"ok": True, "backend": name, "standalone": True, "path": path,
                    "load_seconds": self.load_seconds, "vram_gib": round(vram, 2)}
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)
            return {"ok": False, "error": self.error}

    def load(self, prefer=None):
        if self.mock:
            self.ready = True
            self.current = "mock"
            return {"mock": True}
        if self.backend != "local":
            _p = self.providers.get(self.backend) or {}
            if _p.get("kind") == "local" and _p.get("path"):
                return self._load_standalone(self.backend, _p.get("path"))
            self.ready = True
            self.error = None
            self.current = self.backend + ":" + str((self.providers.get(self.backend) or {}).get("model", ""))
            return {"ok": True, "backend": "cloud", "model": self.cloud.get("model", "")}
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        try:
            self.tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
            import sys as _sys
            dev = os.environ.get("MINGYAN_DEVICE", "cuda").strip().lower()
            print("[engine] device=%r cuda_visible=%r" % (
                dev, os.environ.get("CUDA_VISIBLE_DEVICES")), file=_sys.stderr, flush=True)
            if dev == "cpu":
                model = AutoModelForCausalLM.from_pretrained(
                    BASE, local_files_only=True, dtype=torch.float32,
                    device_map={"": "cpu"}, low_cpu_mem_usage=True)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    BASE, local_files_only=True, dtype=torch.float16, device_map={"": 0})
            model.eval()

            first = None
            for name, path in self.available_adapters().items():
                if first is None:
                    model = PeftModel.from_pretrained(model, path, adapter_name=name)
                    first = name
                else:
                    model.load_adapter(path, adapter_name=name)
                self.adapters[name] = path

            if first is None:
                self.error = "没有可用适配器"
                return {"ok": False, "error": self.error}

            self.model = model
            self.current = prefer if prefer in self.adapters else first
            model.set_adapter(self.current)
            self.ready = True
            self.load_seconds = round(time.time() - t0, 1)
            try:
                vram = torch.cuda.memory_allocated() / 2 ** 30
            except Exception:
                vram = 0
            return {"ok": True, "adapters": list(self.adapters), "current": self.current,
                    "load_seconds": self.load_seconds, "vram_gib": round(vram, 2)}
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            return {"ok": False, "error": self.error}

    def unload(self):
        try:
            import torch
            self.model = None
            self.tok = None
            torch.cuda.empty_cache()
        except Exception:
            pass
        self.ready = False

    def set_adapter(self, name):
        if self.mock:
            self.current = name
            return True
        if name not in self.adapters:
            return False
        self.model.set_adapter(name)
        self.current = name
        return True

    # ---------- 生成 ----------
    def build_messages(self, history, user_input, system=None, tools_enabled=True):
        if system:
            sys = system
        elif self.backend in ("deepseek", "chatgpt"):
            sys = SYS_TOOL if tools_enabled else SYS_THIRD
        else:
            sys = SYS_TOOL if tools_enabled else SYS_DEFAULT
        msgs = [{"role": "system", "content": sys}]
        for m in history[-12:]:
            if m.get("role") in ("user", "assistant"):
                msgs.append({"role": m["role"], "content": m.get("content", "")})
        msgs.append({"role": "user", "content": user_input})
        return msgs

    def generate_stream(self, messages, max_new_tokens=384, temp=0.0):
        """yield (kind, text)，kind ∈ {token, error, done}"""
        if self.mock:
            yield from self._mock_stream(messages)
            return
        if self.backend != "local":
            _p = self.providers.get(self.backend) or {}
            if _p.get("kind") == "local" and _p.get("path"):
                if self.model is None:
                    yield ("error", "底座 %s 尚未加载，请先加载后再对话" % self.backend)
                    return
            else:
                yield from self._cloud_stream(messages, max_new_tokens, temp)
                return

        import torch
        from transformers import TextIteratorStreamer

        with self.lock:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            _dev = next(self.model.parameters()).device
            inputs = self.tok(text, return_tensors="pt").to(_dev)
            kw = dict(**inputs, max_new_tokens=max_new_tokens, repetition_penalty=1.05,
                      pad_token_id=self.tok.eos_token_id)
            if temp and temp > 0:
                kw.update(do_sample=True, temperature=temp, top_p=0.9)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)

            streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
            kw["streamer"] = streamer
            t0 = time.time()
            th = threading.Thread(target=self.model.generate, kwargs=kw)
            th.start()
            n = 0
            for chunk in streamer:
                n += 1
                yield ("token", chunk)
            th.join()
            yield ("done", {"seconds": round(time.time() - t0, 1)})

    def _mock_stream(self, messages):
        last = messages[-1]["content"] if messages else ""
        has_result = "<tool_result>" in last
        if has_result:
            reply = "工具返回的内容我已经读到了，这里做一个总结。"
        elif any(k in last for k in ("搜", "查一下", "最新")):
            reply = '<tool>{"name":"web_search","arguments":{"query":"' + last[:20] + '"}}</tool>'
        elif any(k in last for k in ("截屏", "屏幕")):
            reply = '<tool>{"name":"screenshot","arguments":{"monitor":0}}</tool>'
        elif any(k in last for k in ("写入", "保存", "写文件", "新建文件")):
            reply = '<tool>{"name":"write_file","arguments":{"path":"F:/env/temp/mingyan_mock.txt","content":"hello"}}</tool>'
        elif any(k in last for k in ("文件", "目录", "读取")):
            reply = '<tool>{"name":"list_dir","arguments":{"path":"F:\\\\mingyan"}}</tool>'
        else:
            reply = "（mock 模式）我是铭言，当前未加载真实模型，仅用于界面与工具链路联调。"
        for ch in reply:
            yield ("token", ch)
            time.sleep(0.01)
        yield ("done", {"seconds": 0.1, "mock": True})


if __name__ == "__main__":
    import json
    e = Engine(mock=True)
    print(json.dumps(e.load(), ensure_ascii=False))
    print(json.dumps({k: v for k, v in e.available_adapters().items()}, ensure_ascii=False, indent=1))
    for kind, payload in e.generate_stream(e.build_messages([], "帮我搜一下 Windows 11 最新版本")):
        print(kind, payload if kind != "token" else repr(payload))
        if kind == "done":
            break
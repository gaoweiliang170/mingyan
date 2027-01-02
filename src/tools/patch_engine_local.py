# -*- coding: utf-8 -*-
"""把 engine.py 的三底座从「云端 + API Key」改为「全本地权重」。

qwen     : 千问底 + 铭言三档 LoRA（不变）
deepseek : F:\\mingyan\\models\\DeepSeek-R1-Distill-Qwen-7B
chatgpt  : F:\\mingyan\\models\\GLM-4-9B-Chat（OpenAI 未开放权重，用开源模型承担该角色）

每处替换都断言命中次数，避免静默改错。
"""
import io
import os
import shutil
import sys
import time

ENGINE = r"F:\mingyan\app\engine.py"
CFG = r"F:\mingyan\data\backend.json"
BAK_DIR = r"F:\mingyan\logs"

src = io.open(ENGINE, encoding="utf-8").read()

REPL = []

# 1) 默认三底座配置改为全本地
REPL.append((
    '''# 三底座默认配置：qwen 本地 / deepseek 云端 / chatgpt 云端
DEFAULT_PROVIDERS = {
    "qwen":     {"kind": "local", "label": "千问底座 · 本地三档", "model": "v4pro"},
    "deepseek": {"kind": "cloud", "label": "DeepSeek 底座", "enabled": False,
                 "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "api_key": ""},
    "chatgpt":  {"kind": "cloud", "label": "ChatGPT 底座", "enabled": False,
                 "base_url": "", "model": "gpt-4o-mini", "api_key": ""},
}''',
    '''# 三底座默认配置：全部本地部署，不需要任何 API Key
#   qwen     = 千问底 + 铭言三档 LoRA（v4pro / v4flash / v4air）
#   deepseek = DeepSeek 开源权重，本地文件
#   chatgpt  = ChatGPT 的开源本地替代（OpenAI 未开放权重，由 GLM-4-9B-Chat 承担该角色）
# 若将来拿到云端 key，把 backend.json 里对应项的 kind 改回 "cloud" 即自动走云端。
LOCAL_BASE_DIR = r"F:\\mingyan\\models"
DEFAULT_PROVIDERS = {
    "qwen":     {"kind": "local", "label": "千问底座 · 本地三档", "model": "v4pro"},
    "deepseek": {"kind": "local", "label": "DeepSeek 底座 · 本地权重", "enabled": True,
                 "path": os.path.join(LOCAL_BASE_DIR, "DeepSeek-R1-Distill-Qwen-7B"),
                 "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "api_key": ""},
    "chatgpt":  {"kind": "local", "label": "ChatGPT 底座 · 本地开源替代", "enabled": True,
                 "path": os.path.join(LOCAL_BASE_DIR, "GLM-4-9B-Chat"),
                 "base_url": "", "model": "gpt-4o-mini", "api_key": ""},
}'''))

# 2) 第三方底座用中性 system，避免以铭言身份套在别人的权重上导致串味
REPL.append((
    '''SYS_TOOL = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。''',
    '''SYS_THIRD = ("你是一个乐于助人的 AI 助手。回答准确、诚实、有条理；不确定就说不确定，不编造事实。")
SYS_TOOL = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。'''))

# 3) provider_ready 支持本地 weight 目录校验
REPL.append((
    '''    def provider_ready(self, name):
        p = self.providers.get(name) or {}
        if p.get("kind") == "local":
            return True
        return bool(p.get("enabled") and p.get("api_key") and p.get("base_url"))''',
    '''    def provider_ready(self, name):
        p = self.providers.get(name) or {}
        if p.get("kind") == "local":
            pth = p.get("path") or ""
            if not pth:
                return True
            return os.path.isdir(pth) and os.path.isfile(os.path.join(pth, "config.json"))
        return bool(p.get("enabled") and p.get("api_key") and p.get("base_url"))'''))

# 4) provider_state 暴露本地路径信息
REPL.append((
    '''            out[k] = {
                "label": p.get("label", k),
                "kind": p.get("kind", "cloud"),
                "model": p.get("model", ""),
                "base_url": p.get("base_url", ""),
                "ready": self.provider_ready(k),
                "active": (self.backend == k) or (k == "qwen" and self.backend == "local"),
            }''',
    '''            out[k] = {
                "label": p.get("label", k),
                "kind": p.get("kind", "cloud"),
                "model": p.get("model", ""),
                "path": p.get("path", ""),
                "base_url": p.get("base_url", ""),
                "ready": self.provider_ready(k),
                "active": (self.backend == k) or (k == "qwen" and self.backend == "local"),
            }'''))

# 5) set_backend 支持切到本地独立底座
REPL.append((
    '''        p = self.providers[raw]
        if p.get("kind") == "local":
            return self.set_backend("qwen")
        if not p.get("api_key"):''',
    '''        p = self.providers[raw]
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
        if not p.get("api_key"):'''))

# 6) 新增本地独立底座加载器，并在 load() 中分流
REPL.append((
    '''    def load(self, prefer=None):
        if self.mock:
            self.ready = True
            self.current = "mock"
            return {"mock": True}
        if self.backend != "local":
            self.ready = True
            self.error = None
            self.current = self.backend + ":" + str((self.providers.get(self.backend) or {}).get("model", ""))
            return {"ok": True, "backend": "cloud", "model": self.cloud.get("model", "")}''',
    '''    def _load_standalone(self, name, path):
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
            return {"ok": True, "backend": "cloud", "model": self.cloud.get("model", "")}'''))

# 7) generate_stream 分流：本地独立底座走本地生成
REPL.append((
    '''        if self.backend != "local":
            yield from self._cloud_stream(messages, max_new_tokens, temp)
            return''',
    '''        if self.backend != "local":
            _p = self.providers.get(self.backend) or {}
            if _p.get("kind") == "local" and _p.get("path"):
                if self.model is None:
                    yield ("error", "底座 %s 尚未加载，请先加载后再对话" % self.backend)
                    return
            else:
                yield from self._cloud_stream(messages, max_new_tokens, temp)
                return'''))

# 8) build_messages：第三方本地底座用中性 system
REPL.append((
    '''        sys = system or (SYS_TOOL if tools_enabled else SYS_DEFAULT)''',
    '''        if system:
            sys = system
        elif self.backend in ("deepseek", "chatgpt"):
            sys = SYS_TOOL if tools_enabled else SYS_THIRD
        else:
            sys = SYS_TOOL if tools_enabled else SYS_DEFAULT'''))


def main():
    txt = src
    for i, (old, new) in enumerate(REPL, 1):
        n = txt.count(old)
        if n != 1:
            print(f"[FAIL] patch {i}: matched {n} times")
            print(old[:160])
            return 2
        txt = txt.replace(old, new)
        print(f"[ok] patch {i}")

    os.makedirs(BAK_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(ENGINE, os.path.join(BAK_DIR, f"engine_before_local_{ts}.py"))
    io.open(ENGINE, "w", encoding="utf-8", newline="\n").write(txt)
    print("engine.py written")

    # 重写 backend.json：全部本地
    if os.path.isfile(CFG):
        shutil.copy2(CFG, os.path.join(BAK_DIR, f"backend_cloud_{ts}.json"))
    cfg = {
        "active": "qwen",
        "timeout": 300,
        "providers": {
            "qwen": {"kind": "local", "label": "千问底座 · 本地三档", "model": "v4pro"},
            "deepseek": {"kind": "local", "label": "DeepSeek 底座 · 本地权重", "enabled": True,
                         "path": r"F:\mingyan\models\DeepSeek-R1-Distill-Qwen-7B",
                         "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat",
                         "api_key": ""},
            "chatgpt": {"kind": "local", "label": "ChatGPT 底座 · 本地开源替代", "enabled": True,
                        "path": r"F:\mingyan\models\GLM-4-9B-Chat",
                        "base_url": "", "model": "gpt-4o-mini", "api_key": ""},
        },
    }
    import json
    io.open(CFG, "w", encoding="utf-8", newline="\n").write(
        json.dumps(cfg, ensure_ascii=False, indent=2))
    print("backend.json rewritten (all local)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
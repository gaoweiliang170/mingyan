# -*- coding: utf-8 -*-
"""铭言专用客户端服务端

FastAPI + SSE 流式。负责：
  1. 对话（流式输出，思考过程与正文分离）
  2. 工具循环（模型输出 <tool> -> 执行 -> 回填 <tool_result> -> 继续）
  3. 风险闸门（有副作用的工具需前端确认）
  4. 模型/适配器管理与状态查询

启动：
  python server.py --mock        # 离线联调，不加载模型
  python server.py               # 加载真实模型（需双卡空闲）
"""
import argparse
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import tools as tool_mod
from engine import Engine, SYS_DEFAULT, SYS_TOOL

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_RE = re.compile(r"<tool>\s*(\{.*?\})\s*</tool>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)

app = FastAPI(title="MingYan Desktop")
engine = Engine(mock=False)
stats = {"chats": 0, "tool_calls": 0, "errors": 0}

# 待确认的工具调用：id -> {name, args, result}
PENDING = {}

DANGER_NOTE = {
    "write_file": "将写入或覆盖本地文件",
    "run_shell": "将在本机执行命令",
    "mouse_click": "将移动鼠标并点击",
    "keyboard_type": "将向当前窗口输入文本",
}


def extract_json(text):
    """从文本中提取第一个完整的 JSON 对象（括号配平，跳过字符串内括号）。"""
    if not text:
        return None
    start = text.find("{")
    while start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == chr(92):
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-store, must-revalidate"})


@app.get("/api/status")
def api_status():
    if engine.mock:
        return {"ready": engine.ready, "mock": True, "current": engine.current,
                "adapters": list(engine.available_adapters()), "error": engine.error,
                "load_seconds": engine.load_seconds, "vram_gib": 0, "gpu_free_gib": [],
                "stats": stats, "tools": tool_mod.describe(), "risk": tool_mod.RISK}
    import torch
    try:
        vram = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
        free = []
        for i in range(torch.cuda.device_count()):
            a = torch.cuda.mem_get_info(i)
            free.append(round(a[0] / 2 ** 30, 1))
    except Exception:
        vram, free = 0, []
    return {
        "ready": engine.ready,
        "mock": engine.mock,
        "current": engine.current,
        "backend": engine.backend,
        "providers": engine.provider_state(),
        "adapters": list(engine.adapters) if engine.adapters else list(engine.available_adapters()),
        "error": engine.error,
        "load_seconds": engine.load_seconds,
        "vram_gib": vram,
        "gpu_free_gib": free,
        "stats": stats,
        "tools": tool_mod.describe(),
        "risk": tool_mod.RISK,
    }


@app.post("/api/backend")
def api_backend(payload: dict):
    """切换底座：qwen（本地三档）/ deepseek / chatgpt"""
    return engine.set_backend(payload.get("backend") or payload.get("name") or "",
                              payload.get("config"))


@app.post("/api/load")
def api_load(payload: dict | None = None):
    payload = payload or {}
    engine.mock = bool(payload.get("mock", False))
    return engine.load(prefer=payload.get("adapter"))


@app.post("/api/unload")
def api_unload():
    engine.unload()
    return {"ok": True}


@app.post("/api/adapter")
def api_adapter(payload: dict):
    ok = engine.set_adapter(payload.get("name", ""))
    return {"ok": ok, "current": engine.current}


@app.get("/api/gpu")
def api_gpu():
    import subprocess
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    smi = r"C:\Windows\System32\nvidia-smi.exe"
    if not os.path.exists(smi):
        return {"ok": False, "error": "nvidia-smi not found", "gpus": []}
    try:
        p = subprocess.run(
            [smi, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                  "power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, startupinfo=info)
        raw = (p.stdout or "").strip()
    except Exception as e:
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "gpus": []}
    gpus = []
    for line in raw.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "util": float(parts[2]),
                "mem_used": float(parts[3]),
                "mem_total": float(parts[4]),
                "power": float(parts[5]),
                "power_limit": float(parts[6]),
                "temp": float(parts[7]),
            })
        except Exception:
            continue
    return {"ok": True, "gpus": gpus, "ts": time.strftime("%H:%M:%S")}


@app.get("/api/tools")
def api_tools():
    return {"tools": tool_mod.describe(), "risk": tool_mod.RISK}


@app.post("/api/confirm")
def api_confirm(payload: dict):
    """前端确认或拒绝一个待执行的工具调用。"""
    cid = payload.get("id")
    allow = bool(payload.get("allow"))
    item = PENDING.get(cid)
    if not item:
        return {"ok": False, "error": "该请求已失效"}
    if not allow:
        item["result"] = {"ok": False, "error": "用户拒绝执行该操作"}
        item["event"].set()
        return {"ok": True, "rejected": True}
    item["result"] = tool_mod.execute(item["name"], item["args"])
    stats["tool_calls"] += 1
    item["event"].set()
    return {"ok": True, "result": item["result"]}


@app.post("/api/stop")
def api_stop():
    global STOP_FLAG
    STOP_FLAG = True
    return {"ok": True}


STOP_FLAG = False


@app.post("/api/chat")
async def api_chat(req: Request):
    """SSE 流式对话，含工具循环与风险确认。"""
    global STOP_FLAG
    STOP_FLAG = False
    body = await req.json()
    user_input = (body.get("message") or "").strip()
    history = body.get("history") or []
    tools_enabled = bool(body.get("tools_enabled", True))
    auto_allow = set(body.get("auto_allow") or [])
    max_new = int(body.get("max_tokens", 384))
    temp = float(body.get("temp", 0.0))
    system = body.get("system") or None
    if body.get("deep_think"):
        base_sys = system or (SYS_TOOL if tools_enabled else SYS_DEFAULT)
        system = base_sys + "\n回答前请先在 <think></think> 标签内完成推理，再给出最终答案。"
    max_loops = int(body.get("max_loops", 4))

    def stream():
        global STOP_FLAG
        if not engine.ready:
            yield sse({"type": "error", "message": "模型未加载，请先点「加载模型」"})
            return
        stats["chats"] += 1
        convo = list(history)
        pending_user = user_input
        rounds = 0
        final_text = ""
        TAGS = ["<think>", "</think>", "<tool>", "</tool>"]
        try:
            while rounds <= max_loops:
                rounds += 1
                msgs = engine.build_messages(convo, pending_user, system=system, tools_enabled=tools_enabled)
                mode = "text"
                pending = ""
                text_out = think_out = tool_out = ""
                finished = False

                for kind, payload in engine.generate_stream(msgs, max_new_tokens=max_new, temp=temp):
                    if STOP_FLAG:
                        finished = True
                        break
                    if kind == "done":
                        break
                    if kind != "token":
                        continue
                    pending += payload
                    while pending:
                        if mode == "text":
                            i = pending.find("<")
                            if i < 0:
                                yield sse({"type": "delta", "text": pending})
                                text_out += pending
                                pending = ""
                            elif i > 0:
                                seg = pending[:i]
                                yield sse({"type": "delta", "text": seg})
                                text_out += seg
                                pending = pending[i:]
                            elif pending.startswith("<think>"):
                                pending = pending[7:]
                                mode = "think"
                            elif pending.startswith("<tool>"):
                                pending = pending[6:]
                                mode = "tool"
                            elif any(t.startswith(pending) for t in TAGS):
                                break
                            else:
                                yield sse({"type": "delta", "text": pending[0]})
                                text_out += pending[0]
                                pending = pending[1:]
                        elif mode == "think":
                            j = pending.find("</think>")
                            if j < 0:
                                yield sse({"type": "think", "text": pending})
                                think_out += pending
                                pending = ""
                            else:
                                seg = pending[:j]
                                if seg:
                                    yield sse({"type": "think", "text": seg})
                                    think_out += seg
                                pending = pending[j + 8:]
                                mode = "text"
                        else:
                            j = pending.find("</tool>")
                            if j < 0:
                                tool_out += pending
                                pending = ""
                            else:
                                tool_out += pending[:j]
                                pending = pending[j + 7:]
                                mode = "text"

                # 收尾残留
                if pending:
                    if mode == "text":
                        yield sse({"type": "delta", "text": pending})
                        text_out += pending
                    elif mode == "think":
                        yield sse({"type": "think", "text": pending})
                        think_out += pending
                    else:
                        tool_out += pending
                if finished:
                    yield sse({"type": "stopped"})
                    return

                if not (tools_enabled and tool_out.strip()):
                    final_text = text_out
                    break

                call = extract_json(tool_out.replace("&quot;", chr(34)))
                if not isinstance(call, dict):
                    yield sse({"type": "error", "message": "工具调用格式无法解析：" + tool_out[:200]})
                    final_text = text_out
                    break

                name = call.get("name") or call.get("tool") or ""
                args = call.get("arguments") or call.get("args") or {}
                risk = tool_mod.RISK.get(name, "confirm")
                yield sse({"type": "tool_call", "name": name, "args": args, "risk": risk,
                           "note": DANGER_NOTE.get(name, "")})

                if risk == "confirm" and name not in auto_allow:
                    cid = str(int(time.time() * 1000)) + "-" + str(stats["tool_calls"])
                    ev = threading.Event()
                    PENDING[cid] = {"name": name, "args": args, "event": ev, "result": None}
                    yield sse({"type": "confirm", "id": cid, "name": name, "args": args,
                               "note": DANGER_NOTE.get(name, "")})
                    ev.wait(timeout=300)
                    item = PENDING.pop(cid, None)
                    result = (item or {}).get("result") or {"ok": False, "error": "确认超时，已跳过"}
                else:
                    result = tool_mod.execute(name, args)
                    stats["tool_calls"] += 1

                yield sse({"type": "tool_result", "name": name, "result": result})

                convo.append({"role": "user", "content": pending_user})
                convo.append({"role": "assistant", "content": "<tool>" + json.dumps(call, ensure_ascii=False) + "</tool>"})
                pending_user = "<tool_result>" + json.dumps(result, ensure_ascii=False)[:6000] + "</tool_result>"

            yield sse({"type": "final", "text": final_text})
        except Exception as e:
            stats["errors"] += 1
            yield sse({"type": "error", "message": type(e).__name__ + ": " + str(e)})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
app.mount("/shots", StaticFiles(directory=os.path.join(HERE, "shots"), check_dir=False), name="shots")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-load", action="store_true", help="启动时不加载模型")
    args = ap.parse_args()

    engine.mock = args.mock
    if args.mock:
        engine.load()
    elif not args.no_load:
        print("加载模型 ...", flush=True)
        r = engine.load()
        print("加载结果:", json.dumps(r, ensure_ascii=False), flush=True)

    import uvicorn
    print(f"铭言客户端已启动: http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
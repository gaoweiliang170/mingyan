# -*- coding: utf-8 -*-
"""铭言桌面启动器

职责：
  1. 挑选空闲端口，拉起本地推理服务（复用 F:\\mingyan\\app 的 FastAPI 后端）
  2. 根据显存情况自动选择 GPU / CPU 推理
  3. 用 pywebview 原生窗口承载界面（Edge WebView2 内核）
  4. 窗口关闭时结束后端进程
"""
import os
import sys
import socket
import subprocess
import time
import urllib.parse
import urllib.request

TITLE = "铭言 MingYan"
CREATE_NO_WINDOW = 0x08000000

HERE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))


def resolve_app_dir():
    cand = [
        os.environ.get("MINGYAN_APP"),
        r"F:\mingyan\app",
        os.path.join(HERE, "app"),
        os.path.join(os.path.dirname(HERE), "app"),
    ]
    for c in cand:
        if c and os.path.exists(os.path.join(c, "server.py")):
            return c
    return None


def resolve_python():
    cand = [
        os.environ.get("MINGYAN_PYTHON"),
        r"F:\env\python311\python.exe",
        os.path.join(HERE, "python", "python.exe"),
    ]
    for c in cand:
        if c and os.path.exists(c):
            return c
    return sys.executable


APP = resolve_app_dir()
PY = resolve_python()
LOG = os.path.join(r"F:\mingyan\logs", "desktop.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def gpu_free_mib():
    for exe in ("nvidia-smi", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        try:
            out = subprocess.check_output(
                [exe, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                creationflags=CREATE_NO_WINDOW, timeout=12).decode(errors="ignore")
            vals = []
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[1].isdigit():
                    vals.append(int(parts[1]))
            if vals:
                return max(vals)
        except Exception:
            continue
    return 0


def wait_ready(url, timeout=300, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/api/status", timeout=4) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.2)
    return False


def main():
    if not APP:
        log("找不到后端目录 app（server.py），无法启动")
        _fallback_error("找不到铭言后端目录，请确认 F:\\mingyan\\app 存在。")
        return

    port = free_port()
    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1",
        "HF_HOME": r"F:\env\hf",
        "TORCH_HOME": r"F:\env\torch",
        "TMP": r"F:\env\temp",
        "TEMP": r"F:\env\temp",
        "XDG_CACHE_HOME": r"F:\env\cache",
    })

    free = gpu_free_mib()
    if free < 9000:
        env["MINGYAN_DEVICE"] = "cpu"
        # 必须同时屏蔽 CUDA：否则 peft 会把适配器搬到已被训练占满的显存上
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        log("显存不足（闲置 %d MiB），改用 CPU 推理" % free)
    else:
        env["MINGYAN_DEVICE"] = "cuda"
        log("显存充足（闲置 %d MiB），使用 GPU 推理" % free)

    log("启动后端：%s server.py --port %d" % (PY, port))
    proc = subprocess.Popen(
        [PY, "server.py", "--port", str(port)],
        cwd=APP, env=env, creationflags=CREATE_NO_WINDOW,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    url = "http://127.0.0.1:%d" % port

    # 支持 --q "问题"：启动后自动发起一次对话，便于演示与自检
    _q = ""
    try:
        _args = sys.argv[1:]
        for _i, _a in enumerate(_args):
            if _a in ("--q", "-q") and _i + 1 < len(_args):
                _q = " ".join(_args[_i + 1:])
                break
            if _a.startswith("--q="):
                _q = _a[4:]
                break
    except Exception:
        _q = ""
    win_url = url
    if _q:
        win_url = url + "/?q=" + urllib.parse.quote(_q)
        log("自动提问：%s" % _q)

    ok = wait_ready(url, timeout=300, proc=proc)
    log("后端就绪=%s url=%s" % (ok, url))

    try:
        import webview
    except Exception as e:
        log("pywebview 不可用：%s" % e)
        import webbrowser
        webbrowser.open(url)
        try:
            proc.wait()
        except KeyboardInterrupt:
            pass
        return

    webview.create_window(
        TITLE, win_url,
        width=1320, height=880, min_size=(1000, 660),
        background_color="#08090C", text_select=True,
    )
    _store = os.environ.get("MINGYAN_WEBVIEW_STORE", r"F:\mingyan\data\webview")
    try:
        os.makedirs(_store, exist_ok=True)
    except Exception:
        _store = None
        log("主题存储目录不可用，回退默认存储")
    try:
        webview.start(private_mode=False, storage_path=_store)
    finally:
        log("窗口关闭，结束后端")
        try:
            proc.terminate()
            proc.wait(timeout=12)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _fallback_error(msg):
    try:
        import webview
        webview.create_window(TITLE, html="<div style='font:15px Microsoft YaHei;color:#e9ebf2;background:#08090C;"
                                           "height:100vh;display:flex;align-items:center;justify-content:center'>"
                                           + msg + "</div>", width=620, height=260)
        webview.start()
    except Exception:
        pass


if __name__ == "__main__":
    main()
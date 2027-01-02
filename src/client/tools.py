# -*- coding: utf-8 -*-
"""铭言本地工具执行器

实现模型可调用的 8 个工具，供 server.py 在工具循环中调用。
全部零第三方依赖：截屏用 Pillow.ImageGrab，键鼠用 ctypes 调 Win32 API。

风险分级：
  safe    只读，直接执行
  confirm 有副作用，需前端确认后执行
  blocked 明确禁止
"""
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import time
import urllib.parse

RISK = {
    "read_file": "safe",
    "list_dir": "safe",
    "web_search": "safe",
    "screenshot": "safe",
    "write_file": "confirm",
    "run_shell": "confirm",
    "mouse_click": "confirm",
    "keyboard_type": "confirm",
}

# 允许执行的命令白名单前缀（run_shell 只放行这些）
SHELL_ALLOW = (
    "ipconfig", "dir", "tasklist", "ping", "systeminfo", "whoami", "netstat", "ver",
    "echo", "git status", "git log", "pip list", "nvidia-smi", "python --version",
    "wmic", "type", "findstr", "where", "hostname", "date", "time", "vol", "chkdsk /scan",
)

# 明确禁止的命令片段
SHELL_DENY = (
    "format ", "rm -rf", "del /f", "del /s", "rd /s", "rmdir /s", "shutdown", "reg delete",
    "net user", "net localgroup", "bcdedit", "diskpart", "cipher /w", "vssadmin delete",
    "taskkill /f /im", "sc delete", "takeown", "icacls", "> con", "mkfs",
)

MAX_READ_BYTES = 512 * 1024


def _err(msg):
    return {"ok": False, "error": msg}


def tool_read_file(path):
    if not path:
        return _err("缺少 path 参数")
    p = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isfile(p):
        return _err(f"文件不存在：{p}")
    size = os.path.getsize(p)
    if size > MAX_READ_BYTES:
        return _err(f"文件过大（{size} 字节），超过 512 KB 上限")
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return {"ok": True, "path": p, "bytes": size, "content": f.read()}
    except Exception as e:
        return _err(f"读取失败：{e}")


def tool_write_file(path, content):
    if not path:
        return _err("缺少 path 参数")
    p = os.path.expandvars(os.path.expanduser(path))
    parent = os.path.dirname(p)
    try:
        if parent and not os.path.isdir(parent):
            return _err(f"目录不存在：{parent}")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(content or "")
        return {"ok": True, "path": p, "bytes": os.path.getsize(p)}
    except Exception as e:
        return _err(f"写入失败：{e}")


def tool_list_dir(path):
    if not path:
        return _err("缺少 path 参数")
    p = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isdir(p):
        return _err(f"目录不存在：{p}")
    try:
        items = []
        with os.scandir(p) as it:
            for e in it:
                try:
                    items.append({
                        "name": e.name,
                        "type": "dir" if e.is_dir() else "file",
                        "size": e.stat().st_size if e.is_file() else 0,
                    })
                except Exception:
                    continue
        items.sort(key=lambda x: (x["type"] != "dir", x["name"].lower()))
        return {"ok": True, "path": p, "count": len(items), "items": items[:200]}
    except Exception as e:
        return _err(f"列目录失败：{e}")


def tool_run_shell(command):
    if not command:
        return _err("缺少 command 参数")
    low = command.strip().lower()
    for d in SHELL_DENY:
        if d in low:
            return _err(f"命令包含禁止操作（{d.strip()}），已拦截")
    if not any(low.startswith(a) for a in SHELL_ALLOW):
        return _err("命令不在白名单内，已拦截。可用：ipconfig/dir/tasklist/ping/whoami/git status 等只读命令")
    try:
        r = subprocess.run(command, shell=True, capture_output=True, timeout=60,
                           encoding="utf-8", errors="replace")
        out = (r.stdout or "")[:8000]
        err = (r.stderr or "")[:2000]
        return {"ok": r.returncode == 0, "code": r.returncode, "stdout": out, "stderr": err}
    except subprocess.TimeoutExpired:
        return _err("命令超时（60 秒）")
    except Exception as e:
        return _err(f"执行失败：{e}")


def tool_web_search(query):
    """联网搜索：cn.bing -> so.com -> baidu 三级兜底。返回标题+摘要+链接。"""
    if not query:
        return _err("缺少 query 参数")
    import re
    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    q = urllib.parse.quote(query)
    results = []
    source = ""

    def clean(s):
        s = re.sub(r"<[^>]+>", "", s or "")
        return re.sub(r"\s+", " ", s).strip()

    # 1) cn.bing
    try:
        r = requests.get("https://cn.bing.com/search?q=" + q, headers=headers, timeout=20)
        if r.status_code == 200:
            for href, title, rest in re.findall(
                    r'<li class="b_algo".*?<h2>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?</h2>(.*?)</li>',
                    r.text, re.S)[:6]:
                snip = re.search(r"<p[^>]*>(.*?)</p>", rest, re.S)
                results.append({"title": clean(title), "url": href,
                                "snippet": clean(snip.group(1))[:300] if snip else ""})
            if results:
                source = "bing"
    except Exception:
        pass

    # 2) so.com
    if not results:
        try:
            r = requests.get("https://www.so.com/s?q=" + q, headers=headers, timeout=20)
            if r.status_code == 200:
                for href, title, rest in re.findall(
                        r'<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?</h3>(.*?)(?=<h3|</li>)',
                        r.text, re.S)[:6]:
                    results.append({"title": clean(title), "url": href,
                                    "snippet": clean(rest)[:300]})
                if results:
                    source = "so360"
        except Exception:
            pass

    # 3) baidu
    if not results:
        try:
            r = requests.get("https://www.baidu.com/s?wd=" + q, headers=headers, timeout=20)
            if r.status_code == 200:
                for title, rest in re.findall(
                        r'<h3[^>]*class="[^"]*t[^"]*"[^>]*>.*?<a[^>]*>(.*?)</a>.*?</h3>(.*?)(?=<h3|$)',
                        r.text, re.S)[:6]:
                    results.append({"title": clean(title), "url": "", "snippet": clean(rest)[:300]})
                if results:
                    source = "baidu"
        except Exception:
            pass

    if not results:
        return _err("搜索源均不可达或无可解析结果，本次未能获取联网结果")
    return {"ok": True, "query": query, "source": source, "count": len(results), "results": results}


def tool_screenshot(monitor=0, save_dir=None):
    """截取当前屏幕。zero-dependency：Pillow ImageGrab。"""
    try:
        from PIL import ImageGrab
    except Exception as e:
        return _err(f"Pillow 不可用：{e}")
    save_dir = save_dir or r"F:\mingyan\app\shots"
    os.makedirs(save_dir, exist_ok=True)
    p = os.path.join(save_dir, time.strftime("shot_%Y%m%d_%H%M%S.png"))
    try:
        img = ImageGrab.grab(all_screens=True)
        img.save(p)
        return {"ok": True, "path": p, "width": img.width, "height": img.height}
    except Exception as e:
        return _err(f"截屏失败：{e}")


_u32 = ctypes.windll.user32


def tool_mouse_click(x, y):
    try:
        x, y = int(x), int(y)
    except Exception:
        return _err("x/y 必须是整数")
    sw = _u32.GetSystemMetrics(0)
    sh = _u32.GetSystemMetrics(1)
    if not (0 <= x < sw and 0 <= y < sh):
        return _err(f"坐标 ({x}, {y}) 超出屏幕范围 {sw}x{sh}")
    try:
        _u32.SetCursorPos(x, y)
        time.sleep(0.05)
        _u32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
        _u32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
        return {"ok": True, "x": x, "y": y, "action": "left_click"}
    except Exception as e:
        return _err(f"点击失败：{e}")


def tool_keyboard_type(text):
    """通过剪贴板 + Ctrl+V 输入，避免逐字符键码映射问题。"""
    if text is None:
        return _err("缺少 text 参数")
    try:
        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002
        k32 = ctypes.windll.kernel32
        if not _u32.OpenClipboard(0):
            return _err("无法打开剪贴板")
        try:
            _u32.EmptyClipboard()
            data = ctypes.create_unicode_buffer(text)
            size = ctypes.sizeof(data)
            h = k32.GlobalAlloc(GMEM_MOVEABLE, size)
            ptr = k32.GlobalLock(h)
            ctypes.memmove(ptr, data, size)
            k32.GlobalUnlock(h)
            _u32.SetClipboardData(CF_UNICODETEXT, h)
        finally:
            _u32.CloseClipboard()
        time.sleep(0.1)
        VK_CONTROL, VK_V = 0x11, 0x56
        KEYUP = 0x0002
        _u32.keybd_event(VK_CONTROL, 0, 0, 0)
        _u32.keybd_event(VK_V, 0, 0, 0)
        _u32.keybd_event(VK_V, 0, KEYUP, 0)
        _u32.keybd_event(VK_CONTROL, 0, KEYUP, 0)
        return {"ok": True, "chars": len(text), "method": "clipboard_paste"}
    except Exception as e:
        return _err(f"输入失败：{e}")


DISPATCH = {
    "read_file": lambda a: tool_read_file(a.get("path")),
    "write_file": lambda a: tool_write_file(a.get("path"), a.get("content", "")),
    "list_dir": lambda a: tool_list_dir(a.get("path")),
    "run_shell": lambda a: tool_run_shell(a.get("command")),
    "web_search": lambda a: tool_web_search(a.get("query")),
    "screenshot": lambda a: tool_screenshot(a.get("monitor", 0)),
    "mouse_click": lambda a: tool_mouse_click(a.get("x"), a.get("y")),
    "keyboard_type": lambda a: tool_keyboard_type(a.get("text")),
}


def execute(name, args):
    fn = DISPATCH.get(name)
    if not fn:
        return _err(f"未知工具：{name}")
    try:
        return fn(args or {})
    except Exception as e:
        return _err(f"工具执行异常：{e}")


def describe():
    return {
        "read_file": "读取本地文本文件（≤512KB）",
        "write_file": "写入本地文件",
        "list_dir": "列出目录内容",
        "run_shell": "执行只读系统命令（白名单）",
        "web_search": "联网搜索",
        "screenshot": "截取屏幕",
        "mouse_click": "在坐标处左键单击",
        "keyboard_type": "向焦点窗口输入文本",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(describe(), ensure_ascii=False, indent=2))
    print(json.dumps(tool_list_dir(r"F:\mingyan\app") if os.path.isdir(r"F:\mingyan\app") else tool_list_dir(r"F:\mingyan"), ensure_ascii=False)[:400])
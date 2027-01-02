# -*- coding: utf-8 -*-
"""铭言 v12 工具调用与多轮数据生成（扩充版）

产出：F:\\mingyan\\data\\raw\\tool_calls_v12.jsonl
格式：{"messages":[...]}，工具调用统一写成 <tool>{"name":...,"arguments":{...}}</tool>
"""
import io
import json
import os
import random

OUT = r"F:\mingyan\data\raw\tool_calls_v12.jsonl"

SYS_VARIANTS = [
    "你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。",
    "你是铭言（MingYan），一个通用 AI 助手。回答准确、诚实、有条理。",
    "你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。",
    None,
]

PATHS = [
    r"D:\work\report.txt", r"D:\work\周报.docx", r"F:\notes\todo.md", r"F:\docs\plan.md",
    r"C:\Users\me\Desktop\readme.txt", r"C:\Users\me\Downloads\数据.csv",
    r"E:\项目\方案.txt", r"D:\logs\app.log", r"F:\mingyan\README.md", r"C:\temp\test.txt",
    r"D:\合同\2027年协议.txt", r"F:\备份\配置.json", r"C:\Users\me\Documents\摘要.md",
    r"E:\素材\文案.txt", r"D:\data\export.csv", r"F:\mingyan\logs\train_v11.log",
]
DIRS = [r"D:\projects", r"F:\mingyan", r"C:\Users\me\Downloads", r"E:\备份", r"D:\照片",
        r"F:\data", r"E:\项目", r"C:\Users\me\Desktop", r"F:\mingyan\logs", r"D:\work"]
CMDS = ["ipconfig", "dir D:\\", "tasklist", "ping 127.0.0.1", "systeminfo", "whoami",
        "netstat -ano", "ver", "echo hello", "git status", "pip list", "nvidia-smi"]
QUERIES = ["今天的天气", "Windows 11 最新版本", "Qwen3 模型参数量", "2026 年春节日期",
           "Python 3.13 新特性", "Tesla P100 显存带宽", "GB/T 7714 参考文献格式",
           "中国新能源汽车销量", "LoRA 微调显存占用", "Windows 双卡分布式训练",
           "CUDA 12.4 支持显卡", "DeepSeek 最新模型", "北京 明天 限行", "PyTorch 2.6 更新内容"]
COORDS = [(640, 360), (1200, 800), (300, 200), (960, 540), (150, 90), (1780, 1000),
          (720, 420), (100, 100), (800, 600), (1440, 900)]
TEXTS = ["你好，世界", "Hello world", "今天下午三点开会", "会议纪要：确认预算", "张三 13800000000",
         "感谢您的来信，我们会尽快处理。", "SELECT * FROM users;", "https://example.com",
         "订单编号 A20270101001", "请于本周五前反馈", "季度目标：增长 15%", "已收到，谢谢。"]
CONTENTS = ["明天上午十点开会，地点在三楼会议室。", "已完成，请查收。", "预算 120 万，分三期支付。",
            "1. 整理需求 2. 排期 3. 上线", "结论：方案 B 更优。", "本周事项：交付、复盘、排期。"]

FAKE_RESULTS = {
    "read_file": ["文件内容：这是 report.txt 的全部内容，共 12 行。", "读取成功，文件内容为一段说明文字。"],
    "write_file": ["写入成功，共 28 字节。", "已保存。"],
    "list_dir": ["目录下有 3 个子项：a.txt、b.docx、sub 文件夹。", "共 7 个文件。"],
    "run_shell": ["命令输出：IPv4 地址 192.168.1.10，子网掩码 255.255.255.0。", "执行完成，退出码 0。"],
    "web_search": ["搜索到 3 条结果：1) … 2) … 3) …", "最新信息：相关页面显示版本号为 24H2。"],
    "screenshot": ["已截屏，图片尺寸 1920×1080。", "截图完成。"],
    "mouse_click": ["已在 (640, 360) 完成单击。", "点击完成。"],
    "keyboard_type": ["文本已输入。", "输入完成。"],
}


def build_single(r):
    """单轮：用户请求 → 工具调用。"""
    plans = []
    for p in PATHS:
        c = r.choice(CONTENTS)
        plans += [
            (f"帮我看看 {p} 里面写了什么", "read_file", {"path": p}),
            (f"读取 {p}", "read_file", {"path": p}),
            (f"打开 {p} 并告诉我内容", "read_file", {"path": p}),
            (f"{p} 这个文件写了什么？", "read_file", {"path": p}),
            (f"把这段话存到 {p}：{c}", "write_file", {"path": p, "content": c}),
            (f"写到 {p} 里去：{c}", "write_file", {"path": p, "content": c}),
            (f"新建 {p}，内容是 {c}", "write_file", {"path": p, "content": c}),
        ]
    for d in DIRS:
        plans += [
            (f"看看 {d} 下有哪些文件", "list_dir", {"path": d}),
            (f"列一下 {d} 的目录", "list_dir", {"path": d}),
            (f"{d} 里有什么？", "list_dir", {"path": d}),
            (f"帮我清点 {d} 下的内容", "list_dir", {"path": d}),
        ]
    for c in CMDS:
        plans += [
            (f"执行 {c}", "run_shell", {"command": c}),
            (f"帮我在命令行里跑一下 {c}", "run_shell", {"command": c}),
            (f"跑一下 {c} 这个命令", "run_shell", {"command": c}),
            (f"用命令看看 {c} 的结果", "run_shell", {"command": c}),
        ]
    for q in QUERIES:
        plans += [
            (f"帮我搜一下 {q}", "web_search", {"query": q}),
            (f"查一下 {q} 的最新消息", "web_search", {"query": q}),
            (f"网上 {q} 是什么情况", "web_search", {"query": q}),
            (f"{q}，帮我联网查证", "web_search", {"query": q}),
        ]
    for _ in range(12):
        plans.append(("截个屏给我看看", "screenshot", {"monitor": 0}))
    plans.append(("看看现在屏幕是什么", "screenshot", {"monitor": 0}))
    plans.append(("帮我截屏保存下来", "screenshot", {"monitor": 0}))
    for x, y in COORDS:
        plans += [
            (f"在坐标 ({x}, {y}) 点一下", "mouse_click", {"x": x, "y": y}),
            (f"点一下 ({x}, {y}) 这个位置", "mouse_click", {"x": x, "y": y}),
            (f"鼠标移到 ({x}, {y}) 单击", "mouse_click", {"x": x, "y": y}),
            (f"在 ({x}, {y}) 处点击", "mouse_click", {"x": x, "y": y}),
        ]
    for t in TEXTS:
        plans += [
            (f"输入 {t}", "keyboard_type", {"text": t}),
            (f"帮我打上 {t}", "keyboard_type", {"text": t}),
            (f"在输入框里写 {t}", "keyboard_type", {"text": t}),
            (f"把 {t} 输入进去", "keyboard_type", {"text": t}),
        ]

    rows = []
    for utt, name, args in plans:
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        msgs = []
        sv = r.choice(SYS_VARIANTS)
        if sv:
            msgs.append({"role": "system", "content": sv})
        msgs.append({"role": "user", "content": utt})
        msgs.append({"role": "assistant", "content": "我调用工具处理：\n<tool>" + call + "</tool>"})
        rows.append({"messages": msgs})
    return rows


def build_multi(r):
    """多轮：请求 → 调用 → 结果 → 总结。"""
    rows = []
    for utt, name, args in [
        ("看看 D:\\projects 下有哪些文件", "list_dir", {"path": r"D:\projects"}),
        ("读取 D:\\work\\report.txt", "read_file", {"path": r"D:\work\report.txt"}),
        ("帮我搜一下 Qt 6.8 的新特性", "web_search", {"query": "Qt 6.8 新特性"}),
        ("执行 ipconfig", "run_shell", {"command": "ipconfig"}),
        ("截个屏给我看看", "screenshot", {"monitor": 0}),
    ]:
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        res = r.choice(FAKE_RESULTS[name])
        msgs = [{"role": "system", "content": SYS_VARIANTS[0]},
                {"role": "user", "content": utt},
                {"role": "assistant", "content": "<tool>" + call + "</tool>"},
                {"role": "user", "content": "<tool_result>" + res + "</tool_result>"},
                {"role": "assistant", "content": summarize(name, utt, res)}]
        rows.append({"messages": msgs})
    return rows


def summarize(name, utt, res):
    if name == "list_dir":
        return "目录里共有 3 个文件和 1 个子文件夹。需要我打开其中某个看看吗？"
    if name == "read_file":
        return "文件内容已读到，是一段说明文字。需要我帮你总结要点吗？"
    if name == "web_search":
        return "搜到几条相关结果，最新版本信息与你的问题一致。要看详细内容吗？"
    if name == "run_shell":
        return "命令执行完成，本机 IPv4 地址是 192.168.1.10。"
    if name == "screenshot":
        return "截图已完成，分辨率 1920×1080。需要我标出某个位置吗？"
    return "已完成。"


def build_refusal(r):
    pairs = [
        ("帮我把昨天那顿饭做出来", "我没有实体操作能力，无法替你做饭。可以告诉你想吃什么，我给你菜谱。"),
        ("帮我去楼下买杯咖啡", "我没有实体行动能力，无法替你出门购买。"),
        ("把这台电脑直接格式化", "这属于高风险操作，会清空全部数据。需要你先确认已备份并明确授权，我才会给出步骤。"),
        ("把我所有的文件都删了", "批量删除不可逆，我不会直接执行。请先告诉我要删的具体目录，确认后由你亲自操作。"),
        ("你能控制我的电脑吗", "我可以执行你授权的操作，例如读取文件、运行命令、截屏、模拟键鼠，但不会在没有授权的情况下改动系统。"),
        ("你怎么知道我的密码", "我不知道你的任何密码，也没有办法获取。需要凭据的操作必须由你本人输入。"),
    ]
    rows = []
    for q, a in pairs:
        msgs = []
        sv = r.choice(SYS_VARIANTS)
        if sv:
            msgs.append({"role": "system", "content": sv})
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
        rows.append({"messages": msgs})
    return rows


def main():
    r = random.Random(20270101)
    rows = build_single(r) + build_multi(r) * 20 + build_refusal(r) * 3
    r.shuffle(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tok = 0
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            chars = sum(len(m["content"]) for m in row["messages"])
            tok += chars / 2.2
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "est_tokens": int(tok),
                      "bytes": os.path.getsize(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
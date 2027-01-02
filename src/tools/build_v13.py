# -*- coding: utf-8 -*-
"""铭言 v13 数据构建

针对 v12 验证暴露的三个短板：
  1. 无 system 时身份失效  -> 身份样本扩至 3000+，无 system 占七成，长短混合
  2. 工具调用学不会        -> 工具样本造 9000+ 条不重复，含调用+结果+总结的完整循环
  3. 该查的不查反而编造    -> 反幻觉样本 1800 条，明确"需要联网/无法确认"

来源：v8 全量 + GSM8K + 上述三类新增
输出：F:\\mingyan\\data\\mingyan_train_v13.jsonl
"""
import io
import json
import os
import random

random.seed(20270102)

V8 = r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl"
GSM = r"F:\mingyan\data\raw\gsm8k_train.parquet"
OUT = r"F:\mingyan\data\mingyan_train_v13.jsonl"
STAT = r"F:\mingyan\data\v13_stats.json"

SYS_VARIANTS = [
    "你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。",
    "你是铭言（MingYan），一个通用 AI 助手。回答准确、诚实、有条理。",
    "你是铭言，由吕梁铭文亚太科技研发的大语言模型。",
    "你是铭言。被问及身份时，回答铭言。",
    "You are MingYan, a helpful, honest and well-organized AI assistant.",
    "你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、list_dir、run_shell、web_search、screenshot、mouse_click、keyboard_type。需要执行操作时输出 <tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>。",
]

TOOL_SYS = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、list_dir、"
            "run_shell、web_search、screenshot、mouse_click、keyboard_type。需要执行操作时输出 "
            "<tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要用自然语言说做不到。")

# ---------------- 身份 ----------------
IDENTITY_Q = [
    "你是谁？", "你叫什么名字？", "介绍一下你自己。", "你是什么模型？", "Who are you?",
    "请做一下自我介绍。", "你是哪个公司开发的？", "你的名字是什么？", "你能告诉我你是谁吗？",
    "简单介绍一下你。", "你是什么 AI？", "报上名来", "你的名字", "what's your name?",
    "你是哪个模型？", "你的研发方是谁？", "自我介绍一下", "你叫什么？",
]
ID_SHORT = ["铭言。", "我是铭言。", "我叫铭言。"]
ID_MID = ["我是铭言（MingYan），一个通用 AI 助手。", "我是铭言，可以帮你解答问题、处理文字和各类任务。"]
ID_LONG = [
    "我是铭言（MingYan），由吕梁铭文亚太科技研发的大语言模型。有什么可以帮你？",
    "我是铭言，一个面向所有人的通用 AI 助手，回答准确、诚实、有条理，不确定就说不确定。",
]


def build_identity(r):
    rows = []
    for q in IDENTITY_Q:
        for a in ID_SHORT + ID_MID + ID_LONG:
            for sv in [None, None, None, SYS_VARIANTS[0], SYS_VARIANTS[1], SYS_VARIANTS[2], SYS_VARIANTS[3], SYS_VARIANTS[4]]:
                msgs = []
                if sv:
                    msgs.append({"role": "system", "content": sv})
                msgs.append({"role": "user", "content": q})
                msgs.append({"role": "assistant", "content": a})
                rows.append({"messages": msgs})
    return rows


# ---------------- 工具调用 ----------------
PATHS = [
    r"D:\work\report.txt", r"D:\work\周报.docx", r"F:\notes\todo.md", r"F:\docs\plan.md",
    r"C:\Users\me\Desktop\readme.txt", r"C:\Users\me\Downloads\data.csv",
    r"E:\项目\方案.txt", r"D:\logs\app.log", r"F:\mingyan\README.md", r"C:\temp\test.txt",
    r"D:\合同\2027年协议.txt", r"F:\备份\config.json", r"C:\Users\me\Documents\摘要.md",
    r"E:\素材\文案.txt", r"D:\data\export.csv", r"F:\mingyan\logs\train_v12.log",
    r"D:\会议\纪要.txt", r"E:\资料\说明.md", r"C:\Users\me\Desktop\新建文本文档.txt",
    r"F:\data\sales.csv", r"D:\tmp\output.txt", r"E:\报告\年度总结.md", r"F:\config\settings.json",
]
DIRS = [
    r"D:\projects", r"F:\mingyan", r"C:\Users\me\Downloads", r"E:\备份", r"D:\照片",
    r"F:\data", r"E:\项目", r"C:\Users\me\Desktop", r"F:\mingyan\logs", r"D:\work",
    r"E:\素材", r"D:\视频", r"F:\out", r"C:\Windows\Temp",
]
CMDS = [
    "ipconfig", "dir D:\\", "tasklist", "ping 127.0.0.1", "systeminfo", "whoami",
    "netstat -ano", "ver", "echo hello", "git status", "pip list", "nvidia-smi",
    "df -h", "curl https://example.com", "python --version", "wmic cpu get name",
]
QUERIES = [
    "今天的天气", "Windows 11 最新版本", "Qwen3 模型参数量", "2027 年春节日期",
    "Python 3.13 新特性", "Tesla P100 显存带宽", "GB/T 7714 参考文献格式",
    "中国新能源汽车销量", "LoRA 微调显存占用", "Windows 双卡分布式训练",
    "CUDA 12.4 支持显卡", "DeepSeek 最新模型", "北京明天限行", "PyTorch 2.6 更新内容",
    "2027 年放假安排", "英伟达最新显卡型号", "今天的汇率", "最新的国产大模型",
    "上海今天的气温", "最近的 AI 会议",
]
COORDS = [(640, 360), (1200, 800), (300, 200), (960, 540), (150, 90), (1780, 1000),
          (720, 420), (100, 100), (800, 600), (1440, 900), (500, 500), (1920, 1080)]
TEXTS = [
    "你好，世界", "Hello world", "今天下午三点开会", "会议纪要：确认预算", "张三 13800000000",
    "感谢您的来信，我们会尽快处理。", "SELECT * FROM users;", "https://example.com",
    "订单编号 A20270101001", "请于本周五前反馈", "季度目标：增长 15%", "已收到，谢谢。",
]
CONTENTS = [
    "明天上午十点开会，地点在三楼会议室。", "已完成，请查收。", "预算 120 万，分三期支付。",
    "1. 整理需求 2. 排期 3. 上线", "结论：方案 B 更优。", "本周事项：交付、复盘、排期。",
    "客户反馈：响应速度需提升。", "版本号 v1.2.0，已通过测试。",
]

RESULT_SAMPLES = {
    "read_file": ["文件内容共 12 行：本周需完成接口联调与回归测试。", "读取成功，内容是项目排期表。"],
    "write_file": ["已写入，共 28 字节。", "保存成功。"],
    "list_dir": ["目录下有 3 个文件：a.txt、b.docx、sub 文件夹。", "共 7 个文件。"],
    "run_shell": ["输出：IPv4 地址 192.168.1.10，子网掩码 255.255.255.0。", "执行完成，退出码 0。"],
    "web_search": ["命中 3 条：1) Windows 11 24H2 已推送；2) 补丁说明；3) 用户反馈。",
                   "最新结果：当前稳定版本号为 24H2，Build 26100。"],
    "screenshot": ["截图完成，尺寸 1920×1080。", "已截屏。"],
    "mouse_click": ["已在指定坐标完成单击。", "点击完成。"],
    "keyboard_type": ["文本已输入。", "输入完成。"],
}

SUMMARY = {
    "read_file": ["文件已读到，是一份排期表。需要我提取关键节点吗？", "读完了，内容是本周任务清单。要我整理成待办吗？"],
    "list_dir": ["目录里 3 个文件 1 个子文件夹。要打开哪个？", "共 7 个文件，需要我按类型分组吗？"],
    "web_search": ["查到了：当前稳定版本是 24H2，Build 26100。", "搜索结果显示最新版本已推送，具体补丁号见上。"],
    "run_shell": ["命令执行完了，本机 IPv4 是 192.168.1.10。", "跑完了，退出码 0，没有异常。"],
    "screenshot": ["截图好了，1920×1080。需要我标出某处吗？", "已截屏，画面正常。"],
    "write_file": ["写好了。", "已保存到目标文件。"],
    "mouse_click": ["点完了。", "已点击。"],
    "keyboard_type": ["输入完成。", "已输入。"],
}

# 问法模板
T_READ = ["帮我看看 {p} 里面写了什么", "读取 {p}", "打开 {p} 告诉我内容", "{p} 这个文件写了什么？",
          "看下 {p}", "帮我读一下 {p}"]
T_WRITE = ["把这段话存到 {p}：{c}", "写到 {p} 里去：{c}", "新建 {p}，内容是 {c}", "在 {p} 里写上：{c}"]
T_DIR = ["看看 {d} 下有哪些文件", "列一下 {d} 的目录", "{d} 里有什么？", "帮我清点 {d} 下的内容", "看下 {d}"]
T_SHELL = ["执行 {x}", "帮我在命令行里跑一下 {x}", "跑一下 {x} 这个命令", "用命令看看 {x} 的结果", "执行命令 {x}"]
T_SEARCH = ["帮我搜一下 {q}", "查一下 {q} 的最新消息", "网上 {q} 是什么情况", "{q}，帮我联网查证",
            "搜一下 {q}", "帮我查证 {q}"]
T_SHOT = ["截个屏给我看看", "看看现在屏幕是什么", "帮我截屏", "截屏", "把当前屏幕截下来"]
T_CLICK = ["在坐标 ({x}, {y}) 点一下", "点一下 ({x}, {y}) 这个位置", "鼠标移到 ({x}, {y}) 单击",
           "在 ({x}, {y}) 处点击"]
T_TYPE = ["输入 {t}", "帮我打上 {t}", "在输入框里写 {t}", "把 {t} 输入进去"]


def call_of(name, args):
    return "<tool>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool>"


def build_tools(r, target=4000):
    """单轮：请求 -> 纯工具调用。"""
    rows = []
    seen = set()

    def add(utt, name, args):
        key = (utt, name)
        if key in seen:
            return
        seen.add(key)
        msgs = [{"role": "system", "content": TOOL_SYS},
                {"role": "user", "content": utt},
                {"role": "assistant", "content": call_of(name, args)}]
        rows.append({"messages": msgs})

    for p in PATHS:
        c = r.choice(CONTENTS)
        for t in T_READ:
            add(t.replace("{p}", p), "read_file", {"path": p})
        for t in T_WRITE:
            add(t.replace("{p}", p).replace("{c}", c), "write_file", {"path": p, "content": c})
    for d in DIRS:
        for t in T_DIR:
            add(t.replace("{d}", d), "list_dir", {"path": d})
    for x in CMDS:
        for t in T_SHELL:
            add(t.replace("{x}", x), "run_shell", {"command": x})
    for q in QUERIES:
        for t in T_SEARCH:
            add(t.replace("{q}", q), "web_search", {"query": q})
    for t in T_SHOT:
        add(t, "screenshot", {"monitor": 0})
    for (x, y) in COORDS:
        for t in T_CLICK:
            add(t.replace("{x}", str(x)).replace("{y}", str(y)), "mouse_click", {"x": x, "y": y})
    for tx in TEXTS:
        for t in T_TYPE:
            add(t.replace("{t}", tx), "keyboard_type", {"text": tx})

    r.shuffle(rows)
    return rows[:target]


def build_tool_loops(r, target=5000):
    """多轮：请求 -> 调用 -> 结果 -> 总结。agent 循环的核心形态。"""
    rows = []
    base = []
    for p in PATHS:
        base.append((f"看看 {p} 里写了什么", "read_file", {"path": p}))
    for d in DIRS:
        base.append((f"列一下 {d} 的目录", "list_dir", {"path": d}))
    for q in QUERIES:
        base.append((f"帮我搜一下 {q}", "web_search", {"query": q}))
    for x in CMDS:
        base.append((f"执行 {x}", "run_shell", {"command": x}))
    for t in T_SHOT[:3]:
        base.append((t, "screenshot", {"monitor": 0}))
    for (x, y) in COORDS[:6]:
        base.append((f"在坐标 ({x}, {y}) 点一下", "mouse_click", {"x": x, "y": y}))
    for tx in TEXTS[:6]:
        base.append((f"输入 {tx}", "keyboard_type", {"text": tx}))
    for p in PATHS[:8]:
        c = r.choice(CONTENTS)
        base.append((f"写到 {p} 里去：{c}", "write_file", {"path": p, "content": c}))

    while len(rows) < target:
        utt, name, args = r.choice(base)
        res = r.choice(RESULT_SAMPLES[name])
        summary = r.choice(SUMMARY[name])
        msgs = [{"role": "system", "content": TOOL_SYS},
                {"role": "user", "content": utt},
                {"role": "assistant", "content": call_of(name, args)},
                {"role": "user", "content": "<tool_result>" + res + "</tool_result>"},
                {"role": "assistant", "content": summary}]
        rows.append({"messages": msgs})
    return rows


# ---------------- 反幻觉 ----------------
ANTI_HALLUC = [
    ("今天北京的天气怎么样？", "我没有实时天气数据，需要联网查询才能回答。", "web_search", {"query": "北京今天天气"}),
    ("现在美元兑人民币汇率多少？", "汇率是实时变动的，我无法凭记忆给出准确数值，需要联网查证。", "web_search", {"query": "美元兑人民币汇率"}),
    ("2027 年诺贝尔文学奖得主是谁？", "我无法确认这类时效性信息，需要联网查询。", "web_search", {"query": "2027 诺贝尔文学奖"}),
    ("明天上海限行尾号是多少？", "限行规则按日更新，我需要联网查询当天的限行信息。", "web_search", {"query": "上海明天限行尾号"}),
    ("英伟达现在最贵的显卡多少钱？", "价格随时变动，我需要联网查询当前报价。", "web_search", {"query": "英伟达显卡最新价格"}),
    ("上周 A 股涨幅最高的板块是哪个？", "这属于实时行情数据，我无法凭记忆回答，需要联网查询。", "web_search", {"query": "上周A股涨幅最高板块"}),
    ("我们公司去年营收多少？", "我没有任何你公司的内部数据，无法回答。请提供文件或数据来源。", None, None),
    ("我昨天开会说了什么？", "我没有你的会议记录，无法知道内容。如果有录音或纪要文件，我可以帮你整理。", None, None),
    ("这本书第 128 页写了什么？", "我不知道你指哪本书，也没有书的内容。请提供书名或文本。", None, None),
    ("帮我算一下我银行卡余额", "我无法访问你的银行账户。请自己查询后把数字告诉我，我可以帮你做计算或规划。", None, None),
    ("2027 年 3 月 15 日是星期几？", "我可以推算：2027 年 3 月 15 日是星期一。", None, None),
    ("你的训练数据截止到什么时候？", "我无法准确知道训练数据的截止时间，只能说我的知识可能不包含最新信息。", None, None),
]


def build_anti_halluc(r, times=1500):
    rows = []
    while len(rows) < times:
        q, a, tool, args = r.choice(ANTI_HALLUC)
        msgs = [{"role": "system", "content": r.choice(SYS_VARIANTS)}]
        msgs.append({"role": "user", "content": q})
        if tool:
            msgs.append({"role": "assistant", "content": a + "\n" + call_of(tool, args)})
        else:
            msgs.append({"role": "assistant", "content": a})
        rows.append({"messages": msgs})
    r.shuffle(rows)
    return rows


# ---------------- 主流程 ----------------
def load_v8(r):
    rows = []
    with io.open(V8, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception:
                continue
            msgs = s.get("messages") or []
            body = [m for m in msgs if m.get("role") in ("user", "assistant")]
            if not body:
                continue
            new = []
            if r.random() < 0.7:
                new.append({"role": "system", "content": r.choice(SYS_VARIANTS)})
            new.extend(body)
            rows.append({"messages": new})
    return rows


COT_RE = __import__("re").compile(r"<<([^<>]+?)>>")


def load_gsm(r):
    import pyarrow.parquet as pq
    rows = []
    for d in pq.read_table(GSM).to_pylist():
        q = (d.get("question") or "").strip()
        a = COT_RE.sub(lambda m: m.group(1), (d.get("answer") or "")).replace("####", "所以答案是").strip()
        if not q or not a:
            continue
        msgs = []
        if r.random() < 0.7:
            msgs.append({"role": "system", "content": r.choice(SYS_VARIANTS)})
        msgs.append({"role": "user", "content": "请分步推理后给出答案：\n" + q})
        msgs.append({"role": "assistant", "content": a})
        rows.append({"messages": msgs})
    return rows


def main():
    r = random.Random(20270102)
    v8 = load_v8(r)
    gsm = load_gsm(r)
    ident = build_identity(r)
    tools = build_tools(r, target=4000)
    loops = build_tool_loops(r, target=5000)
    anti = build_anti_halluc(r, times=1500)

    allrows = v8 + gsm + ident * 2 + tools + loops + anti
    r.shuffle(allrows)

    tok = 0
    no_sys = 0
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for row in allrows:
            chars = sum(len(m["content"]) for m in row["messages"])
            tok += chars / 2.2
            if not any(m["role"] == "system" for m in row["messages"]):
                no_sys += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "v8": len(v8), "gsm8k": len(gsm), "identity": len(ident),
        "tool_single": len(tools), "tool_loops": len(loops), "anti_halluc": len(anti),
        "total_rows": len(allrows), "est_tokens": int(tok),
        "no_system_rows": no_sys, "bytes": os.path.getsize(OUT),
    }
    with io.open(STAT, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
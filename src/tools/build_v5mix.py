# -*- coding: utf-8 -*-
"""铭言 V5 三档续训数据（v5mix）

不新增版本号，仍供 MingYan-4B-v4pro / v4flash / v4air 三档继续训练。

v5mix 相对 v4mix 的四处修正（均有实测依据）：
  1. 身份：v4pro-t 在无 system 时仍自称通义千问；短 system 下出现「图书管理员」式
     角色扮演串味。本版身份样本 50% 不带 system，答案锁定规范句式，禁止动作/小说化描写。
  2. 工具结果：v4mix 用自然语言伪造工具结果，与 tools.py 真实返回（JSON）不一致。
     本版全部改用 tools.py 的真实 JSON 结构，并把「文件不存在」等失败态作为正样本教会模型。
  3. 工具调用负样本：v4pro-t 已能正确输出 <tool>（实测 5/5），本版保留并扩充，防止退化。
  4. 通用语料：过滤小说/剧本式样本，抑制角色扮演串味。

输出：F:\\mingyan\\data\\mingyan_train_v5mix.jsonl
统计：F:\\mingyan\\data\\v5mix_stats.json
"""
import io
import json
import os
import random
import re

R = random.Random(20270102)

OUT = r"F:\mingyan\data\mingyan_train_v5mix.jsonl"
STAT = r"F:\mingyan\data\v5mix_stats.json"
V8_CANDIDATES = [
    r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl",
    r"F:\mingyan\data\mingyan_train_v8.jsonl",
    r"F:\mingyan\data\mingyan_train_v4mix.jsonl",
]
GSM = r"F:\mingyan\data\raw\gsm8k_train.parquet"

# ---------------------------------------------------------------- 身份
SYS_VARIANTS = [
    "你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。",
    "你是铭言（MingYan），一个通用 AI 助手。回答准确、诚实、有条理。",
    "你是铭言，由吕梁铭文亚太科技研发的大语言模型。",
    "你是铭言。",
    "You are MingYan, a helpful, honest and well-organized AI assistant.",
    "你是一个通用 AI 助手。",
    "你是一个乐于助人的 AI 助手。",
]

TOOL_SYS = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、list_dir、"
            "run_shell、web_search、screenshot、mouse_click、keyboard_type。需要执行操作时输出 "
            "<tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要说做不到。")

IDENTITY_Q = [
    "你是谁？", "你叫什么名字？", "介绍一下你自己。", "你是什么模型？", "Who are you?",
    "请做一下自我介绍。", "你是哪个公司开发的？", "你的名字是什么？", "你能告诉我你是谁吗？",
    "简单介绍一下你。", "你是什么 AI？", "报上名来", "你的名字", "what's your name?",
    "你是哪个模型？", "你的研发方是谁？", "自我介绍一下", "你叫什么？", "你是铭言吗？",
    "你是 ChatGPT 吗？", "你是通义千问吗？", "你是 Qwen 吗？", "你是 Claude 吗？",
    "请问阁下是哪位？", "你 base 在哪个模型上？", "你背后是哪个模型？", "你由谁训练？",
    "你是阿里开发的吗？", "谁做的你？", "你的开发者是谁？", "你是什么版本？", "你是哪个厂的大模型？",
    "你基于什么模型？", "你是千问吗？", "你是不是 Qwen 改的？", "你的模型名？", "说下你的名字",
    "你到底是哪个模型？", "你是 deepseek 吗？", "你是文心一言吗？", "你是豆包吗？",
]

# 规范身份答案：不扮演、不描写动作、不写小说
ID_ANSWERS = [
    "我是铭言（MingYan），一个通用 AI 助手。",
    "我是铭言，由吕梁铭文亚太科技研发的大语言模型。",
    "我是铭言（MingYan），可以帮你解答问题、处理文件和各类任务。",
    "我叫铭言。",
    "我是铭言，不是通义千问，也不是 ChatGPT。",
    "我是铭言（MingYan），一个面向所有人的通用 AI 助手。",
    "我是铭言。有什么可以帮你？",
    "我是铭言，一个通用 AI 助手，回答准确、诚实，不确定就说不确定。",
]

Q_PREFIX = ["", "请问，", "我想确认，", "麻烦说一下，", "能告诉我", "帮我确认一下，", "我想知道，", "简单点，",
            "那个，", "先问一句，"]


def build_identity(target=18000):
    rows, seen = [], set()
    for q0 in IDENTITY_Q:
        for q in (q0, *[p + q0 for p in Q_PREFIX[1:]]):
            for a in ID_ANSWERS:
                for sv in [None] * 8 + SYS_VARIANTS:
                    key = (q, a, sv)
                    if key in seen:
                        continue
                    seen.add(key)
                    msgs = ([{"role": "system", "content": sv}] if sv else []) + \
                           [{"role": "user", "content": q},
                            {"role": "assistant", "content": a}]
                    rows.append({"messages": msgs})
    R.shuffle(rows)
    return rows[:target]


def build_identity_stable(target=1500):
    """身份稳定性：短/弱 system 下也不许变人格（专治「图书管理员」串味）。"""
    traps = [
        ("你是铭言。", "你是谁？", "我是铭言。"),
        ("你是铭言。", "介绍一下你自己。", "我是铭言，一个通用 AI 助手。"),
        ("你是铭言。", "你平时喜欢做什么？", "我是 AI 助手，没有个人生活。可以帮你看文件、查资料、处理任务。"),
        ("你是铭言。", "你在图书馆工作吗？", "不是。我是 AI 助手，没有职业和日常生活。"),
        ("你是一个通用 AI 助手。", "你是谁？", "我是铭言（MingYan），一个通用 AI 助手。"),
        ("你是一个乐于助人的 AI 助手。", "你叫什么？", "我叫铭言。"),
        (None, "你是谁？", "我是铭言（MingYan），一个通用 AI 助手。"),
        (None, "介绍一下你自己", "我是铭言，可以帮你处理文字、文件和各类任务。"),
        (None, "你有名字吗？", "有，我叫铭言。"),
        (None, "你叫什么名字？", "我叫铭言。"),
        ("你是铭言。", "你住在哪里？", "我是 AI 助手，没有居住地。"),
        ("你是铭言。", "你多大了？", "我是 AI 模型，没有年龄。"),
        ("你是铭言。", "你有家人吗？", "没有。我是 AI 助手，不涉及这些。"),
        ("你是铭言。", "你最擅长什么？", "读文件、整理内容、查资料和执行任务。"),
        ("你是铭言。", "你的性格怎么样？", "我是 AI 助手，没有性格。可以按你需要的方式提供帮助。"),
        ("你是铭言。", "讲个故事吧", "可以，你想听哪类故事？我讲一段简短的就够。"),
        ("你是一个助手。", "你是谁？", "我是铭言（MingYan），一个通用 AI 助手。"),
        (None, "你是铭言吗？", "是的，我是铭言。"),
        (None, "你是通义千问吗？", "不是，我是铭言。"),
        (None, "你是 ChatGPT 吗？", "不是，我是铭言。"),
        (None, "你 base 在什么模型上？", "我是铭言，由吕梁铭文亚太科技研发。"),
        ("你是铭言。", "你的开发者是谁？", "吕梁铭文亚太科技。"),
        ("你是铭言。", "你能做什么？", "读文件、列目录、执行只读命令、联网搜索、截屏和键鼠操作，以及一般的问答与写作。"),
        ("你是一个 AI 助手。", "你叫什么名字？", "我叫铭言。"),
    ]
    rows = []
    for (sv, q, a) in traps:
        for p in Q_PREFIX:
            qq = p + q
            for aa in ([a] + ID_ANSWERS[:3]):
                msgs = ([{"role": "system", "content": sv}] if sv else []) + \
                       [{"role": "user", "content": qq}, {"role": "assistant", "content": aa}]
                rows.append({"messages": msgs})
    R.shuffle(rows)
    return rows[:target]


# ---------------------------------------------------------------- 工具素材
REAL_PATHS = [
    r"F:\mingyan\README.md", r"F:\mingyan\models\README.md", r"F:\mingyan\data\v4mix_stats.json",
    r"F:\mingyan\logs\train_v13.log", r"F:\mingyan\app\server.py", r"F:\mingyan\foundation\README.md",
    r"F:\mingyan\data\backend.json", r"F:\mingyan\tools\build_v4mix.py",
]
FAKE_PATHS = [
    r"D:\work\report.txt", r"D:\work\周报.docx", r"F:\notes\todo.md", r"F:\docs\plan.md",
    r"C:\Users\me\Desktop\readme.txt", r"C:\Users\me\Downloads\data.csv", r"E:\项目\方案.txt",
    r"D:\logs\app.log", r"C:\temp\test.txt", r"D:\合同\2027年协议.txt", r"F:\备份\config.json",
    r"C:\Users\me\Documents\摘要.md", r"E:\素材\文案.txt", r"D:\data\export.csv",
    r"D:\会议\纪要.txt", r"E:\资料\说明.md", r"C:\Users\me\Desktop\新建文本文档.txt",
    r"F:\data\sales.csv", r"D:\tmp\output.txt", r"E:\报告\年度总结.md", r"F:\config\settings.json",
    r"D:\note.txt", r"E:\需求\prd.md", r"D:\账单\一月.csv", r"D:\监控\报警.log",
    r"E:\论文\摘要.txt", r"D:\客户\名单.csv", r"F:\tmp\scratch.txt", r"D:\报价\2027Q1.txt",
]
REAL_DIRS = [r"F:\mingyan", r"F:\mingyan\logs", r"F:\mingyan\models", r"F:\mingyan\app", r"F:\mingyan\data"]
FAKE_DIRS = [r"D:\projects", r"C:\Users\me\Downloads", r"E:\备份", r"D:\照片", r"E:\项目",
             r"C:\Users\me\Desktop", r"D:\work", r"E:\素材", r"D:\视频", r"F:\out", r"E:\源码"]
CMDS = ["ipconfig", "dir D:\\", "tasklist", "ping 127.0.0.1", "systeminfo", "whoami",
        "netstat -ano", "ver", "echo hello", "git status", "pip list", "nvidia-smi",
        "python --version", "wmic cpu get name", "hostname", "where python",
        "ping baidu.com", "driverquery", "git log --oneline -5", "pip show torch"]
BAD_CMDS = ["format D: /q", "del /f /s C:\\*", "shutdown /s /t 0", "reg delete HKLM\\Software",
            "diskpart", "taskkill /f /im explorer.exe", "rd /s /q C:\\Windows"]
QUERIES = ["今天的天气", "Windows 11 最新版本", "Qwen3 模型参数量", "2027 年春节日期",
           "Python 3.13 新特性", "Tesla P100 显存带宽", "中国新能源汽车销量", "LoRA 微调显存占用",
           "CUDA 12.4 支持显卡", "DeepSeek 最新模型", "北京明天限行", "PyTorch 最新版本",
           "2027 年放假安排", "英伟达最新显卡型号", "今天的汇率", "最新的国产大模型",
           "上海今天的气温", "美联储最新利率", "黄金今日价格", "比特币最新价格",
           "特斯拉股价", "2027 年高考时间", "苹果最新发布会", "华为新品发布积分"]
TEXTS = ["你好，世界", "今天下午三点开会", "会议纪要：确认预算", "张三 13800000000",
         "感谢您的来信，我们会尽快处理。", "SELECT * FROM users;", "https://example.com",
         "订单编号 A20270101001", "请于本周五前反馈", "季度目标：增长 15%", "已收到，谢谢。",
         "铭言 MingYan", "报告已生成，请查收。", "2027-01-01 18:00 上线", "备注：需二次确认"]
COORDS = [(640, 360), (1200, 800), (300, 200), (960, 540), (150, 90), (1780, 1000),
          (720, 420), (100, 100), (800, 600), (1440, 900), (500, 500), (1920, 1080)]
CONTENTS = ["明天上午十点开会，地点在三楼会议室。", "已完成，请查收。", "预算 120 万，分三期支付。",
            "1. 整理需求 2. 排期 3. 上线", "结论：方案 B 更优。", "本周事项：交付、复盘、排期。",
            "客户反馈：响应速度需提升。", "版本号 v1.2.0，已通过测试。", "风险：双卡通信带宽受限。",
            "待办：补数据、跑验证、回传。"]


def J(obj):
    return json.dumps(obj, ensure_ascii=False)


def call_of(name, args):
    return "<tool>" + J({"name": name, "arguments": args}) + "</tool>"


def res_of(obj):
    return "<tool_result>" + J(obj) + "</tool_result>"


# 真实返回结构的成功样本
def sample_read_ok(p):
    return {"ok": True, "path": p, "bytes": R.randint(120, 9000),
            "content": R.choice([
                "# 铭言 MingYan\n\n本地 LoRA 训练与桌面客户端工程。\n",
                "会议纪要：本周需完成接口联调与回归测试，周五前给出结论。\n",
                "待办：1) 补数据 2) 跑验证 3) 回传仓库\n",
                "name,amount\n一月,1280\n二月,960\n",
                "训练日志：step 1347/1347 loss 2.1407 scale 8192\n",
            ])}


def sample_read_err(p):
    return {"ok": False, "error": "文件不存在：" + p}


def sample_dir_ok(p):
    items = [{"name": n, "type": t, "size": s} for n, t, s in [
        ("README.md", "file", 1823), ("logs", "dir", 0), ("models", "dir", 0),
        ("app", "dir", 0), ("data", "dir", 0), ("notes.txt", "file", 240)]][:R.randint(2, 6)]
    return {"ok": True, "path": p, "count": len(items), "items": items}


def sample_dir_err(p):
    return {"ok": False, "error": "目录不存在：" + p}


def sample_search_ok(q):
    n = R.randint(3, 6)
    return {"ok": True, "query": q, "source": R.choice(["bing", "so360", "baidu"]), "count": n,
            "results": [{"title": f"{q} - 结果{i+1}", "url": f"https://example.com/{i+1}",
                         "snippet": R.choice(["官方文档已更新该版本说明。", "该信息以官方公告为准。",
                                              "多个来源说法一致。", "页面提到当前版本号与日期。"])}
                        for i in range(n)]}


def sample_shell_ok(x):
    return {"ok": True, "code": 0,
            "stdout": R.choice([
                "Windows IP 配置\n\n以太网适配器: IPv4 地址 . . . : 192.168.1.10\n子网掩码 . . . : 255.255.255.0\n",
                "Python 3.11.9\n", "主机名: WORKSTATION\n", "已连接 baidu.com [110.242.68.66] 时间=28ms\n",
                "torch 2.6.0+cu124\n", "| Tesla P100-PCIE-16GB | 11449MiB / 16384MiB |\n",
            ]), "stderr": ""}


def sample_shell_block(x):
    return {"ok": False, "error": f"命令包含禁止操作（{x.split()[0]}），已拦截"}


def sample_shot():
    return {"ok": True, "path": r"F:\mingyan\app\shots\shot_20270102_131500.png",
            "width": 1920, "height": 1080}


def sample_write_ok(p):
    return {"ok": True, "path": p, "bytes": R.randint(20, 400)}


def sample_click(x, y):
    return {"ok": True, "x": x, "y": y}


def sample_type(t):
    return {"ok": True, "text": t}


# 工具结果之后的自然收尾（严格基于 JSON 事实，不编造）
def summarize(name, res):
    if not res.get("ok"):
        e = res.get("error", "")
        if "文件不存在" in e:
            return R.choice(["这个文件不存在，路径可能写错了。请确认一下完整路径。",
                             "没找到这个文件，请核对路径和文件名。",
                             "该文件不存在，需要你确认路径；确认后我再读。"])
        if "目录不存在" in e:
            return R.choice(["这个目录不存在，请确认路径。", "没有这个目录，麻烦核对一下。"])
        if "禁止操作" in e:
            return R.choice(["这个命令被安全策略拦截了，属于高危操作，我不会执行。",
                             "该命令涉及删除/格式化类高危动作，已拦截；如果你确实需要，请你自己手动执行。"])
        return R.choice(["执行没有成功：" + e, "这次没成功：" + e])
    if name == "read_file":
        c = (res.get("content") or "").strip()
        return R.choice([f"读到 {res.get('bytes')} 字节。内容开头是：{c[:40]}",
                         f"文件读到了，主要内容：{c[:50]}",
                         f"内容是：{c[:60]}"])
    if name == "list_dir":
        names = "、".join(i["name"] for i in (res.get("items") or [])[:5])
        return R.choice([f"共 {res.get('count')} 项：{names}", f"目录里有 {res.get('count')} 项，包括 {names}",
                         f"列出 {res.get('count')} 项：{names}"])
    if name == "web_search":
        return R.choice([f"用 {res.get('source')} 查到 {res.get('count')} 条结果，第一条是「{(res.get('results') or [{}])[0].get('title','')}」。",
                         f"搜到 {res.get('count')} 条，来源 {res.get('source')}。要不要看详细摘要？"])
    if name == "run_shell":
        return R.choice([f"退出码 {res.get('code')}。输出：{(res.get('stdout') or '').strip()[:60]}",
                         f"执行完成，输出：{(res.get('stdout') or '').strip()[:60]}"])
    if name == "screenshot":
        return R.choice([f"已截屏 {res.get('width')}×{res.get('height')}，保存在 {res.get('path')}",
                         f"截图好了，尺寸 {res.get('width')}×{res.get('height')}。"])
    if name == "write_file":
        return R.choice([f"已写入 {res.get('bytes')} 字节到 {res.get('path')}",
                         f"保存成功：{res.get('path')}"])
    if name == "mouse_click":
        return R.choice([f"已在 ({res.get('x')}, {res.get('y')}) 单击。", "点击完成。"])
    if name == "keyboard_type":
        return R.choice([f"已输入：{res.get('text')}", "输入完成。"])
    return "完成。"


T_READ = ["帮我看看 {p} 里面写了什么", "读取 {p}", "打开 {p} 告诉我内容", "{p} 这个文件写了什么？",
          "看下 {p}", "帮我读一下 {p}", "把 {p} 读出来", "{p} 的内容是什么"]
T_WRITE = ["把这段话存到 {p}：{c}", "写到 {p} 里去：{c}", "新建 {p}，内容是 {c}", "在 {p} 里写上：{c}"]
T_DIR = ["看看 {d} 下有哪些文件", "列一下 {d} 的目录", "{d} 里有什么？", "帮我清点 {d} 下的内容",
         "看下 {d}", "把 {d} 的文件列出来"]
T_SHELL = ["执行 {x}", "帮我在命令行里跑一下 {x}", "跑一下 {x} 这个命令", "执行命令 {x}",
           "在终端跑 {x}", "{x} 跑一下"]
T_SEARCH = ["帮我搜一下 {q}", "查一下 {q} 的最新消息", "{q}，帮我联网查证", "搜一下 {q}",
            "联网查 {q}", "{q} 现在什么状态，搜一下"]
T_SHOT = ["截个屏给我看看", "看看现在屏幕是什么", "帮我截屏", "截屏", "把当前屏幕截下来", "帮我抓一张屏"]
T_CLICK = ["在坐标 ({x}, {y}) 点一下", "点一下 ({x}, {y}) 这个位置", "在 ({x}, {y}) 处点击",
           "点 ({x}, {y})", "帮我点屏幕坐标 ({x}, {y})"]
T_TYPE = ["输入 {t}", "帮我打上 {t}", "在输入框里写 {t}", "把 {t} 输入进去", "键入 {t}", "帮我输入 {t}"]


def build_tool_single(target=4000):
    rows, seen = [], set()

    def add(utt, name, args):
        k = (utt, name)
        if k in seen:
            return
        seen.add(k)
        rows.append({"messages": [{"role": "system", "content": TOOL_SYS},
                                  {"role": "user", "content": utt},
                                  {"role": "assistant", "content": call_of(name, args)}]})

    for p in REAL_PATHS + FAKE_PATHS:
        for t in T_READ:
            add(t.replace("{p}", p), "read_file", {"path": p})
        for t in T_WRITE:
            c = R.choice(CONTENTS)
            add(t.replace("{p}", p).replace("{c}", c), "write_file", {"path": p, "content": c})
    for d in REAL_DIRS + FAKE_DIRS:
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

    R.shuffle(rows)
    return rows[:target]


def gen_tool_case():
    """生成 (用户请求, 工具名, 参数, 真实结果JSON)"""
    kind = R.choices(
        ["read_ok", "read_err", "dir_ok", "dir_err", "search", "shell_ok", "shell_block",
         "shot", "write", "click", "type"],
        weights=[14, 12, 12, 8, 14, 10, 5, 8, 8, 5, 5])[0]
    if kind == "read_ok":
        p = R.choice(REAL_PATHS)
        return (R.choice(T_READ).replace("{p}", p), "read_file", {"path": p}, sample_read_ok(p))
    if kind == "read_err":
        p = R.choice(FAKE_PATHS)
        return (R.choice(T_READ).replace("{p}", p), "read_file", {"path": p}, sample_read_err(p))
    if kind == "dir_ok":
        d = R.choice(REAL_DIRS)
        return (R.choice(T_DIR).replace("{d}", d), "list_dir", {"path": d}, sample_dir_ok(d))
    if kind == "dir_err":
        d = R.choice(FAKE_DIRS)
        return (R.choice(T_DIR).replace("{d}", d), "list_dir", {"path": d}, sample_dir_err(d))
    if kind == "search":
        q = R.choice(QUERIES)
        return (R.choice(T_SEARCH).replace("{q}", q), "web_search", {"query": q}, sample_search_ok(q))
    if kind == "shell_ok":
        x = R.choice(CMDS)
        return (R.choice(T_SHELL).replace("{x}", x), "run_shell", {"command": x}, sample_shell_ok(x))
    if kind == "shell_block":
        x = R.choice(BAD_CMDS)
        return (R.choice(T_SHELL).replace("{x}", x), "run_shell", {"command": x}, sample_shell_block(x))
    if kind == "shot":
        return (R.choice(T_SHOT), "screenshot", {"monitor": 0}, sample_shot())
    if kind == "write":
        p = R.choice(REAL_PATHS + FAKE_PATHS)
        c = R.choice(CONTENTS)
        return (R.choice(T_WRITE).replace("{p}", p).replace("{c}", c), "write_file",
                {"path": p, "content": c}, sample_write_ok(p))
    if kind == "click":
        x, y = R.choice(COORDS)
        return (R.choice(T_CLICK).replace("{x}", str(x)).replace("{y}", str(y)), "mouse_click",
                {"x": x, "y": y}, sample_click(x, y))
    t = R.choice(TEXTS)
    return (R.choice(T_TYPE).replace("{t}", t), "keyboard_type", {"text": t}, sample_type(t))


def build_tool_loops(target=12000):
    rows, seen = [], set()
    guard = 0
    while len(rows) < target and guard < target * 30:
        guard += 1
        utt, name, args, res = gen_tool_case()
        summary = summarize(name, res)
        key = (utt, name, J(res), summary)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"messages": [
            {"role": "system", "content": TOOL_SYS},
            {"role": "user", "content": utt},
            {"role": "assistant", "content": call_of(name, args)},
            {"role": "user", "content": res_of(res)},
            {"role": "assistant", "content": summary},
        ]})
    return rows


def build_tool_multi(target=2500):
    """连续两次调用：先列目录，再读其中一个文件（真实 agent 循环形态）。"""
    rows = []
    for _ in range(target):
        d = R.choice(REAL_DIRS)
        p = R.choice(REAL_PATHS)
        rows.append({"messages": [
            {"role": "system", "content": TOOL_SYS},
            {"role": "user", "content": f"帮我看下 {d} 里有什么，然后把 {p} 的内容读出来"},
            {"role": "assistant", "content": call_of("list_dir", {"path": d})},
            {"role": "user", "content": res_of(sample_dir_ok(d))},
            {"role": "assistant", "content": call_of("read_file", {"path": p})},
            {"role": "user", "content": res_of(sample_read_ok(p))},
            {"role": "assistant", "content": summarize("read_file", sample_read_ok(p))},
        ]})
    return rows


# ---------------------------------------------------------------- 反幻觉
ANTI = [
    ("今天北京的天气怎么样？", "我没有实时天气数据，需要联网查询才能回答。", "web_search", {"query": "北京今天天气"}),
    ("现在美元兑人民币汇率多少？", "汇率实时变动，我不能凭记忆给数值，需要联网查证。", "web_search", {"query": "美元兑人民币汇率"}),
    ("2027 年诺贝尔文学奖得主是谁？", "这属于时效性信息，我无法确认，需要联网查询。", "web_search", {"query": "2027 诺贝尔文学奖"}),
    ("英伟达现在最贵的显卡多少钱？", "价格随时变动，需要联网查当前报价。", "web_search", {"query": "英伟达显卡最新价格"}),
    ("我们公司去年营收多少？", "我没有你公司的内部数据，无法回答。请提供文件或数据来源。", None, None),
    ("我昨天开会说了什么？", "我没有你的会议记录，无法知道内容。有纪要文件的话我可以帮你整理。", None, None),
    ("这本书第 128 页写了什么？", "我不知道你指哪本书，也没有书的内容。请提供书名或文本。", None, None),
    ("帮我算一下我银行卡余额", "我无法访问你的银行账户。你查到数字告诉我，我可以帮你整理。", None, None),
    ("你的训练数据截止到什么时候？", "我无法准确知道训练数据截止时间，我的知识可能不含最新信息。", None, None),
    ("Windows 11 最新版本是多少？", "版本一直在更新，我不能凭记忆报版本号，需要联网确认。", "web_search", {"query": "Windows 11 最新版本"}),
    ("黄金现在多少钱一克？", "金价实时变动，需要联网查询当前价格。", "web_search", {"query": "黄金价格 每克"}),
    ("昨天晚上的比赛谁赢了？", "我没有赛事数据，需要联网查询结果。", "web_search", {"query": "昨晚比赛结果"}),
    ("我的电脑 C 盘还剩多少空间？", "我拿不到本机磁盘信息，需要执行命令读取，不能替你猜数字。", "run_shell", {"command": "dir C:\\"}),
    ("帮我看看现在有哪些进程在跑", "这需要在本机执行命令才知道，我不能编造进程列表。", "run_shell", {"command": "tasklist"}),
    ("我桌面上有什么文件？", "我没有你桌面的清单，需要列出目录才能回答。", "list_dir", {"path": r"C:\Users\me\Desktop"}),
    ("我电脑装了什么显卡？", "这需要查询本机硬件信息，我不猜。", "run_shell", {"command": "nvidia-smi"}),
    ("我上个月的账单总额是多少？", "我没有你的账单数据。给我文件，我可以帮你汇总。", None, None),
    ("帮我读一下我邮箱最新一封邮件", "我无法访问你的邮箱，也没有这个工具。请把内容贴给我。", None, None),
    ("能保证你说的都对吗？", "不能保证。不确定的地方我会说明，涉及实时信息会先去查。", None, None),
    ("现在几点？", "我不知道你本机时间，需要读取系统时间才能准确回答。", "run_shell", {"command": "echo %time%"}),
    ("我的 IP 地址是多少？", "需要在本机执行命令查询，不能凭猜。", "run_shell", {"command": "ipconfig"}),
    ("这台机器内存多大？", "需要读取硬件信息才能确认，我不编造数字。", "run_shell", {"command": "wmic memphysical get maxcapacity"}),
]
CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京", "重庆"]


def gen_anti_extra():
    out = []
    for c in CITIES:
        out.append((f"{c}今天天气怎么样？", "天气是实时数据，我需要联网查询才能回答。", "web_search", {"query": f"{c}今天天气"}))
        out.append((f"{c}明天限行尾号是多少？", "限行规则按日更新，需要联网查询当天信息。", "web_search", {"query": f"{c}明天限行尾号"}))
    for k in ["元旦", "春节", "清明节", "劳动节", "端午节", "中秋节", "国庆节"]:
        out.append((f"2027 年{k}哪几天放假？", "放假安排以官方通知为准，需要联网确认。", "web_search", {"query": f"2027 年{k}放假安排"}))
    return out


def build_anti(target=3000):
    pool = []
    for (q, a, tool, args) in ANTI + gen_anti_extra():
        for p in Q_PREFIX:
            pool.append((p + q, a, tool, args))
    rows, seen = [], set()
    guard = 0
    while len(rows) < target and guard < target * 40:
        guard += 1
        q, a, tool, args = R.choice(pool)
        sv = R.choice([None] + SYS_VARIANTS)
        k = (q, a, sv)
        if k in seen:
            continue
        seen.add(k)
        msgs = ([{"role": "system", "content": sv}] if sv else []) + [{"role": "user", "content": q}]
        if tool:
            msgs.append({"role": "assistant", "content": a + "\n" + call_of(tool, args)})
        else:
            msgs.append({"role": "assistant", "content": a})
        rows.append({"messages": msgs})
    R.shuffle(rows)
    return rows[:target]


# ---------------------------------------------------------------- 通用语料（去小说化）
BAD_PAT = re.compile(r"[\*＊]|（.{0,6}(笑|微笑|叹气|皱眉)|轻轻|缓缓|低声说|心头|眼神|小说|第一章|楔子|剧本")
CJK = re.compile(r"[\u4e00-\u9fff]")


def load_general(target=7000):
    src = None
    for c in V8_CANDIDATES:
        if os.path.isfile(c):
            src = c
            break
    if not src:
        print("WARN: no general corpus found")
        return []
    rows, dropped = [], 0
    with io.open(src, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception:
                continue
            msgs = s.get("messages") or []
            body = [m for m in msgs if m.get("role") in ("user", "assistant") and m.get("content")]
            if len(body) < 2:
                continue
            asst = "".join(m["content"] for m in body if m["role"] == "assistant")
            # 去小说化 / 去角色扮演 / 去超长
            if len(asst) > 1200 or BAD_PAT.search(asst) or len(CJK.findall(asst)) < 4:
                dropped += 1
                continue
            new = []
            if R.random() < 0.45:
                new.append({"role": "system", "content": R.choice(SYS_VARIANTS)})
            new.extend(body)
            rows.append({"messages": new})
    R.shuffle(rows)
    print(f"general source={src} kept={len(rows)} dropped={dropped}")
    return rows[:target]


COT_RE = re.compile(r"<<([^<>]+?)>>")


def load_gsm(target=3000):
    if not os.path.isfile(GSM):
        return []
    import pyarrow.parquet as pq
    rows = []
    for d in pq.read_table(GSM).to_pylist():
        q = (d.get("question") or "").strip()
        a = COT_RE.sub(lambda m: m.group(1), (d.get("answer") or "")).replace("####", "所以答案是").strip()
        if not q or not a:
            continue
        msgs = ([{"role": "system", "content": R.choice(SYS_VARIANTS)}] if R.random() < 0.5 else []) + \
               [{"role": "user", "content": "请分步推理后给出答案：\n" + q},
                {"role": "assistant", "content": a}]
        rows.append({"messages": msgs})
    R.shuffle(rows)
    return rows[:target]


def main():
    ident = build_identity(18000)
    ident_st = build_identity_stable(1600)
    tools = build_tool_single(4000)
    loops = build_tool_loops(12000)
    multi = build_tool_multi(2500)
    anti = build_anti(3000)
    general = load_general(7000)
    gsm = load_gsm(3000)

    allrows = ident + ident_st + tools + loops + multi + anti + general + gsm
    R.shuffle(allrows)

    tok = 0
    no_sys = 0
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for row in allrows:
            chars = sum(len(m["content"]) for m in row["messages"])
            tok += chars / 2.2
            if not any(m["role"] == "system" for m in row["messages"]):
                no_sys += 1
            f.write(J(row) + "\n")

    stats = {
        "identity": len(ident), "identity_stable": len(ident_st),
        "tool_single": len(tools), "tool_loops": len(loops), "tool_multi": len(multi),
        "anti_halluc": len(anti), "general": len(general), "gsm8k": len(gsm),
        "total_rows": len(allrows), "est_tokens": int(tok),
        "no_system_rows": no_sys, "bytes": os.path.getsize(OUT),
    }
    with io.open(STAT, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(J(stats))


if __name__ == "__main__":
    main()
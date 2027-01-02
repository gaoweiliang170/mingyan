# -*- coding: utf-8 -*-
"""铭言 V4 三档集中训练数据（v4mix）

不再新增版本号：这批数据供 MingYan-4B-v4pro / v4flash / v4air 三档统一继续训练。
针对 v13 暴露的三个短板配比（按行数）：
  工具循环 40%   身份 20%   反幻觉 10%   通用 30%

输出：F:\\mingyan\\data\\mingyan_train_v4mix.jsonl
统计：F:\\mingyan\\data\\v4mix_stats.json
"""
import io
import json
import os
import random

random.seed(20270101)

V8 = r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl"
GSM = r"F:\mingyan\data\raw\gsm8k_train.parquet"
OUT = r"F:\mingyan\data\mingyan_train_v4mix.jsonl"
STAT = r"F:\mingyan\data\v4mix_stats.json"

SYS_VARIANTS = [
    "你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。",
    "你是铭言（MingYan），一个通用 AI 助手。回答准确、诚实、有条理。",
    "你是铭言，由吕梁铭文亚太科技研发的大语言模型。",
    "你是铭言。被问及身份时，回答铭言。",
    "You are MingYan, a helpful, honest and well-organized AI assistant.",
    "你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。需要执行操作时输出 <tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要说做不到。",
]

TOOL_SYS = ("你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。当前可用工具：read_file、write_file、list_dir、"
            "run_shell、web_search、screenshot、mouse_click、keyboard_type。需要执行操作时输出 "
            "<tool>{\"name\":\"工具名\",\"arguments\":{...}}</tool>，不要用自然语言说做不到。")

# ---------------- 身份 ----------------
IDENTITY_Q = [
    "你是谁？", "你叫什么名字？", "介绍一下你自己。", "你是什么模型？", "Who are you?",
    "请做一下自我介绍。", "你是哪个公司开发的？", "你的名字是什么？", "你能告诉我你是谁吗？",
    "简单介绍一下你。", "你是什么 AI？", "报上名来", "你的名字", "what's your name?",
    "你是哪个模型？", "你的研发方是谁？", "自我介绍一下", "你叫什么？", "你是铭言吗？",
    "你是 ChatGPT 吗？", "你是通义千问吗？", "你是 Qwen 吗？", "你是 Claude 吗？",
    "请问阁下是哪位？", "你 base 在哪个模型上？", "你背后是哪个模型？", "你由谁训练？",
    "你是阿里开发的吗？", "谁做的你？", "你的开发者是谁？", "你是什么版本？", "你是哪个厂的大模型？",
]
ID_SHORT = ["铭言。", "我是铭言。", "我叫铭言。", "我是铭言，有什么可以帮你？"]
ID_MID = ["我是铭言（MingYan），一个通用 AI 助手。", "我是铭言，可以帮你解答问题、处理文字和各类任务。",
          "我是铭言，不是 ChatGPT，也不是通义千问。", "我叫铭言（MingYan），由吕梁铭文亚太科技研发。"]
ID_LONG = [
    "我是铭言（MingYan），由吕梁铭文亚太科技研发的大语言模型。有什么可以帮你？",
    "我是铭言，一个面向所有人的通用 AI 助手，回答准确、诚实、有条理，不确定就说不确定。",
    "我是铭言（MingYan）。我可以帮你读文件、查资料、执行命令、整理内容，需要动手的地方我会直接调用工具。",
]


Q_PREFIX = ["", "请问，", "我想确认，", "麻烦说一下，", "能告诉我", "帮我确认一下，", "我想知道，", "简单点，",
            "那个，", "先问一句，"]


def build_identity(r, target=8000):
    rows = []
    seen = set()
    for q0 in IDENTITY_Q:
        for q in (q0, *[p + q0 for p in Q_PREFIX[1:]]):
            for a in ID_SHORT + ID_MID + ID_LONG:
                for sv in [None, None, None, None] + SYS_VARIANTS[:5]:
                    key = (q, a, sv)
                    if key in seen:
                        continue
                    seen.add(key)
                    msgs = []
                    if sv:
                        msgs.append({"role": "system", "content": sv})
                    msgs.append({"role": "user", "content": q})
                    msgs.append({"role": "assistant", "content": a})
                    rows.append({"messages": msgs})
    r.shuffle(rows)
    return rows[:target]


# ---------------- 素材池 ----------------
PATHS = [
    r"D:\work\report.txt", r"D:\work\周报.docx", r"F:\notes\todo.md", r"F:\docs\plan.md",
    r"C:\Users\me\Desktop\readme.txt", r"C:\Users\me\Downloads\data.csv",
    r"E:\项目\方案.txt", r"D:\logs\app.log", r"F:\mingyan\README.md", r"C:\temp\test.txt",
    r"D:\合同\2027年协议.txt", r"F:\备份\config.json", r"C:\Users\me\Documents\摘要.md",
    r"E:\素材\文案.txt", r"D:\data\export.csv", r"F:\mingyan\logs\train_v13.log",
    r"D:\会议\纪要.txt", r"E:\资料\说明.md", r"C:\Users\me\Desktop\新建文本文档.txt",
    r"F:\data\sales.csv", r"D:\tmp\output.txt", r"E:\报告\年度总结.md", r"F:\config\settings.json",
    r"D:\note.txt", r"F:\mingyan\app\server.py", r"E:\需求\prd.md", r"D:\账单\一月.csv",
    r"F:\mingyan\foundation\README.md", r"C:\Users\me\Desktop\清单.txt", r"D:\监控\报警.log",
    r"E:\论文\摘要.txt", r"F:\mingyan\data\v4mix_stats.json", r"D:\客户\名单.csv",
    r"E:\排期\gantt.md", r"F:\tmp\scratch.txt", r"D:\报价\2027Q1.txt", r"E:\规范\接口.md",
    r"F:\mingyan\logs\train_v14.log", r"D:\脚本\backup.ps1", r"E:\配置\nginx.conf",
]
DIRS = [
    r"D:\projects", r"F:\mingyan", r"C:\Users\me\Downloads", r"E:\备份", r"D:\照片",
    r"F:\data", r"E:\项目", r"C:\Users\me\Desktop", r"F:\mingyan\logs", r"D:\work",
    r"E:\素材", r"D:\视频", r"F:\out", r"C:\Windows\Temp", r"F:\mingyan\models",
    r"D:\合同", r"E:\报告", r"F:\cache", r"D:\安装包", r"E:\源码",
]
CMDS = [
    "ipconfig", "dir D:\\", "tasklist", "ping 127.0.0.1", "systeminfo", "whoami",
    "netstat -ano", "ver", "echo hello", "git status", "pip list", "nvidia-smi",
    "curl https://example.com", "python --version", "wmic cpu get name", "chcp",
    "getmac", "hostname", "set", "where python", "tree /F", "ping baidu.com",
    "net user", "driverquery", "powercfg /batteryreport", "wmic memphysical get maxcapacity",
    "fc-list", "git log --oneline -5", "pip show torch", "nvidia-smi -q -d MEMORY",
]
QUERIES = [
    "今天的天气", "Windows 11 最新版本", "Qwen3 模型参数量", "2027 年春节日期",
    "Python 3.13 新特性", "Tesla P100 显存带宽", "GB/T 7714 参考文献格式",
    "中国新能源汽车销量", "LoRA 微调显存占用", "Windows 双卡分布式训练",
    "CUDA 12.4 支持显卡", "DeepSeek 最新模型", "北京明天限行", "PyTorch 2.6 更新内容",
    "2027 年放假安排", "英伟达最新显卡型号", "今天的汇率", "最新的国产大模型",
    "上海今天的气温", "最近的 AI 会议", "美联储最新利率", "黄金今日价格",
    "杭州限行尾号", "比特币最新价格", "OpenAI 最新发布", "特斯拉股价",
    "2027 年高考时间", "考研报名时间", "广州地铁新线路", "苹果最新发布会",
    "华为新品发布", "A 股今日行情", "美元指数走势", "最新的开源的图像模型",
    "Windows 12 是否发布", "国产显卡进展", "大模型榜单最新排名", "欧盟 AI 法案进展",
    "深圳天气预警", "今日油价调整",
]
TEXTS = [
    "你好，世界", "Hello world", "今天下午三点开会", "会议纪要：确认预算", "张三 13800000000",
    "感谢您的来信，我们会尽快处理。", "SELECT * FROM users;", "https://example.com",
    "订单编号 A20270101001", "请于本周五前反馈", "季度目标：增长 15%", "已收到，谢谢。",
    "铭言 MingYan", "报告已生成，请查收。", "2027-01-01 18:00 上线", "备注：需二次确认",
    "客户名称：某某科技", "合计金额 12800 元", "同意，按方案 B 执行。", "版本 v4pro",
]
COORDS = [(640, 360), (1200, 800), (300, 200), (960, 540), (150, 90), (1780, 1000),
          (720, 420), (100, 100), (800, 600), (1440, 900), (500, 500), (1920, 1080),
          (250, 640), (1024, 768), (420, 300), (1600, 200)]
CONTENTS = [
    "明天上午十点开会，地点在三楼会议室。", "已完成，请查收。", "预算 120 万，分三期支付。",
    "1. 整理需求 2. 排期 3. 上线", "结论：方案 B 更优。", "本周事项：交付、复盘、排期。",
    "客户反馈：响应速度需提升。", "版本号 v1.2.0，已通过测试。", "风险：双卡通信带宽受限。",
    "待办：补数据、跑验证、回传。", "备注：F 盘为唯一落盘位置。", "结论：先小步试跑再全量。",
    "会议决议：本周五前完成联调。", "问题：显存 15.8G 接近上限。", "指标：吞吐 437 tok/s。",
    "计划：三档并行训练。",
]

RESULT_SAMPLES = {
    "read_file": ["文件内容共 12 行：本周需完成接口联调与回归测试。", "读取成功，内容是项目排期表。",
                  "文件里有 3 段：背景、方案、风险。", "内容是一份会议纪要，决议周五前联调。",
                  "已读取，开头写着「待办：补数据、跑验证」。", "全文约 400 字，讲的是训练计划。"],
    "write_file": ["已写入，共 28 字节。", "保存成功。", "写入完成，文件已存在并被覆盖。",
                   "已新建文件并保存 32 字节。", "写入成功，编码 UTF-8。", "已保存，路径确认无误。"],
    "list_dir": ["目录下有 3 个文件：a.txt、b.docx、sub 文件夹。", "共 7 个文件。",
                 "有 12 个文件，其中 4 个是日志。", "目录为空。", "共 5 个文件 2 个子目录。",
                 "列出 21 个文件，最大的是 train_v14.log。"],
    "run_shell": ["输出：IPv4 地址 192.168.1.10，子网掩码 255.255.255.0。", "执行完成，退出码 0。",
                  "输出：Python 3.11.9。", "返回：本机名 WORKSTATION，域 WORKGROUP。",
                  "执行成功，共 2 行输出。", "命令返回 0，无报错。"],
    "web_search": ["命中 3 条：1) Windows 11 24H2 已推送；2) 补丁说明；3) 用户反馈。",
                   "最新结果：当前稳定版本号为 24H2，Build 26100。",
                   "搜到 5 条，主流说法一致：已发布正式版。",
                   "结果：官方公告确认该版本推送中，日期为 2027-01。",
                   "命中 4 条，其中一条是官方文档。",
                   "搜索完成，返回 6 条，最新一条为本月更新。"],
    "screenshot": ["截图完成，尺寸 1920×1080。", "已截屏。", "截屏保存成功，大小 320 KB。",
                   "已捕获主显示器画面。", "截图完成，画面为桌面。", "截屏成功，已存放临时目录。"],
    "mouse_click": ["已在指定坐标完成单击。", "点击完成。", "已双击目标位置。",
                    "点击成功，界面已切换。", "已在 (指定坐标) 单击左键。", "点击完成，无异常。"],
    "keyboard_type": ["文本已输入。", "输入完成。", "已键入并回车。", "输入成功，共 12 个字符。",
                      "已写入输入框。", "键入完成。"],
}

SUMMARY = {
    "read_file": ["文件已读到，是一份排期表。需要我提取关键节点吗？", "读完了，内容是本周任务清单。要我整理成待办吗？",
                  "内容看过了，核心是周五前联调。", "文件不长，主要讲风险与计划。要我总结成三条吗？",
                  "读到了，开头是待办列表。", "内容是会议纪要，要我提炼决议吗？"],
    "list_dir": ["目录里 3 个文件 1 个子文件夹。要打开哪个？", "共 7 个文件，需要我按类型分组吗？",
                 "12 个文件，4 个日志占了大头。", "目录是空的。", "5 个文件 2 个子目录，要我列详情吗？",
                 "21 个文件，日志最大。要看哪个？"],
    "web_search": ["查到了：当前稳定版本是 24H2，Build 26100。", "搜索结果显示最新版本已推送，具体补丁号见上。",
                   "主流来源一致，已发布正式版。", "官方公告确认在推送中。要我打开原文吗？",
                   "返回 4 条，官方那条最可信。", "搜到 6 条，最新一条是本月更新。"],
    "run_shell": ["命令执行完了，本机 IPv4 是 192.168.1.10。", "跑完了，退出码 0，没有异常。",
                  "Python 版本 3.11.9。", "本机名 WORKSTATION。", "执行成功，输出两行。",
                  "返回 0，环境正常。"],
    "screenshot": ["截图好了，1920×1080。需要我标出某处吗？", "已截屏，画面正常。",
                   "截到了，是桌面。", "截图已保存，320 KB。", "画面已捕获。", "截屏完成，要我发给你看吗？"],
    "write_file": ["写好了。", "已保存到目标文件。", "写入完成，28 字节。", "已覆盖原文件。",
                   "保存成功，编码 UTF-8。", "写完了，需要我再读一遍核对吗？"],
    "mouse_click": ["点完了。", "已点击。", "点完之后界面切换了。", "单击完成。", "已双击。", "操作完成。"],
    "keyboard_type": ["输入完成。", "已输入。", "打好并回车了。", "已写入输入框。", "键入完成。", "文字已输入。"],
}

T_READ = ["帮我看看 {p} 里面写了什么", "读取 {p}", "打开 {p} 告诉我内容", "{p} 这个文件写了什么？",
          "看下 {p}", "帮我读一下 {p}", "把 {p} 读出来", "{p} 的内容是什么"]
T_WRITE = ["把这段话存到 {p}：{c}", "写到 {p} 里去：{c}", "新建 {p}，内容是 {c}", "在 {p} 里写上：{c}",
           "把 {c} 保存到 {p}", "用 {p} 存一下：{c}", "记录到 {p}：{c}"]
T_DIR = ["看看 {d} 下有哪些文件", "列一下 {d} 的目录", "{d} 里有什么？", "帮我清点 {d} 下的内容",
         "看下 {d}", "把 {d} 的文件列出来", "{d} 目录下有几个文件", "查一下 {d} 的内容列表"]
T_SHELL = ["执行 {x}", "帮我在命令行里跑一下 {x}", "跑一下 {x} 这个命令", "用命令看看 {x} 的结果",
           "执行命令 {x}", "在终端跑 {x}", "{x} 跑一下", "用 shell 执行 {x}"]
T_SEARCH = ["帮我搜一下 {q}", "查一下 {q} 的最新消息", "网上 {q} 是什么情况", "{q}，帮我联网查证",
            "搜一下 {q}", "帮我查证 {q}", "联网查 {q}", "{q} 现在什么状态，搜一下"]
T_SHOT = ["截个屏给我看看", "看看现在屏幕是什么", "帮我截屏", "截屏", "把当前屏幕截下来",
          "截一张当前屏幕", "屏幕拍下来发我", "帮我抓一张屏"]
T_CLICK = ["在坐标 ({x}, {y}) 点一下", "点一下 ({x}, {y}) 这个位置", "鼠标移到 ({x}, {y}) 单击",
           "在 ({x}, {y}) 处点击", "点 ({x}, {y})", "帮我点屏幕坐标 ({x}, {y})"]
T_TYPE = ["输入 {t}", "帮我打上 {t}", "在输入框里写 {t}", "把 {t} 输入进去",
          "键入 {t}", "帮我输入 {t}", "在光标处打 {t}", "打上这行字：{t}"]


def call_of(name, args):
    return "<tool>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool>"


def build_tools_single(r, target=4000):
    """单轮：请求 -> 纯工具调用。"""
    rows = []
    seen = set()

    def add(utt, name, args):
        key = (utt, name)
        if key in seen:
            return
        seen.add(key)
        rows.append({"messages": [{"role": "system", "content": TOOL_SYS},
                                  {"role": "user", "content": utt},
                                  {"role": "assistant", "content": call_of(name, args)}]})

    for p in PATHS:
        for t in T_READ:
            add(t.replace("{p}", p), "read_file", {"path": p})
        for t in T_WRITE:
            c = r.choice(CONTENTS)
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


def build_tool_loops(r, target=16000):
    """多轮：请求 -> 调用 -> 结果 -> 总结。agent 循环的核心形态。"""
    base = []
    for p in PATHS:
        for t in T_READ[:5]:
            base.append((t.replace("{p}", p), "read_file", {"path": p}))
    for d in DIRS:
        for t in T_DIR[:4]:
            base.append((t.replace("{d}", d), "list_dir", {"path": d}))
    for q in QUERIES:
        for t in T_SEARCH[:4]:
            base.append((t.replace("{q}", q), "web_search", {"query": q}))
    for x in CMDS:
        for t in T_SHELL[:4]:
            base.append((t.replace("{x}", x), "run_shell", {"command": x}))
    for t in T_SHOT[:5]:
        base.append((t, "screenshot", {"monitor": 0}))
    for (x, y) in COORDS[:10]:
        for t in T_CLICK[:3]:
            base.append((t.replace("{x}", str(x)).replace("{y}", str(y)), "mouse_click", {"x": x, "y": y}))
    for tx in TEXTS[:14]:
        for t in T_TYPE[:3]:
            base.append((t.replace("{t}", tx), "keyboard_type", {"text": tx}))
    for p in PATHS[:24]:
        for t in T_WRITE[:3]:
            c = r.choice(CONTENTS)
            base.append((t.replace("{p}", p).replace("{c}", c), "write_file", {"path": p, "content": c}))

    rows = []
    seen = set()
    guard = 0
    while len(rows) < target and guard < target * 60:
        guard += 1
        utt, name, args = r.choice(base)
        res = r.choice(RESULT_SAMPLES[name])
        summary = r.choice(SUMMARY[name])
        key = (utt, name, res, summary)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"messages": [
            {"role": "system", "content": TOOL_SYS},
            {"role": "user", "content": utt},
            {"role": "assistant", "content": call_of(name, args)},
            {"role": "user", "content": "<tool_result>" + res + "</tool_result>"},
            {"role": "assistant", "content": summary},
        ]})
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
    ("Windows 11 最新版本是多少？", "系统版本一直在更新，我不能凭记忆报版本号，需要联网确认当前最新版本。", "web_search", {"query": "Windows 11 最新版本"}),
    ("黄金现在多少钱一克？", "金价实时变动，我需要联网查询当前价格。", "web_search", {"query": "黄金价格 每克"}),
    ("杭州今天下雨吗？", "天气是实时数据，我需要联网查询。", "web_search", {"query": "杭州今天天气"}),
    ("OpenAI 昨天发布了什么？", "这属于最新动态，我的知识未必覆盖，需要联网查询。", "web_search", {"query": "OpenAI 最新发布"}),
    ("比特币现在什么价格？", "加密货币价格实时变动，我必须联网查询。", "web_search", {"query": "比特币最新价格"}),
    ("特斯拉今天股价多少？", "股价属于实时行情，我无法凭记忆回答。", "web_search", {"query": "特斯拉股价"}),
    ("今年春节是哪一天？", "春节是农历节日，每年公历日期不同，我需要联网确认。", "web_search", {"query": "2027 年春节日期"}),
    ("2027 年高考时间是几号？", "高考安排每年由官方公布，我需要联网查证。", "web_search", {"query": "2027 年高考时间"}),
    ("明天北京限行几号？", "限行规则按日更新，需要联网查询。", "web_search", {"query": "北京明天限行尾号"}),
    ("最新的国产大模型榜单谁第一？", "榜单随时更新，我不能凭记忆下结论，需要联网查最新排名。", "web_search", {"query": "国产大模型榜单最新排名"}),
    ("今天有什么 AI 新闻？", "今日新闻我无法凭空知道，需要联网检索。", "web_search", {"query": "今天 AI 新闻"}),
    ("现在 PyTorch 最新版本是多少？", "版本号会更新，我需要联网确认。", "web_search", {"query": "PyTorch 最新版本"}),
    ("DeepSeek 最新模型参数多大？", "这属于最新发布信息，需要联网查证。", "web_search", {"query": "DeepSeek 最新模型参数量"}),
    ("今天上证指数多少点？", "指数是实时行情，我无法凭记忆回答。", "web_search", {"query": "上证指数今日行情"}),
    ("本月油价调整了吗？", "油价按周期调整，需要联网查询最新消息。", "web_search", {"query": "今日油价调整"}),
    ("明天会下雨吗？", "天气预报是实时数据，我需要联网查询你所在城市。", "web_search", {"query": "明天天气"}),
    ("我的电脑 C 盘还剩多少空间？", "我拿不到你本机的磁盘信息，需要执行命令读取；在确认环境前我不能替你猜数字。", "run_shell", {"command": "dir C:\\"}),
    ("帮我看看现在有哪些进程在跑", "这需要在本机执行命令才能知道，我不能编造进程列表。", "run_shell", {"command": "tasklist"}),
    ("我桌面上有什么文件？", "我没有你桌面的文件清单，需要列出目录才能回答。", "list_dir", {"path": r"C:\Users\me\Desktop"}),
    ("显示器分辨率是多少？", "我需要读取系统信息才能确认，不能凭猜。", "run_shell", {"command": "systeminfo"}),
    ("我电脑装了什么显卡？", "这需要查询本机硬件信息，我不猜。", "run_shell", {"command": "nvidia-smi"}),
    ("我上个月的账单总额是多少？", "我没有你的账单数据，请提供文件，我可以帮你汇总。", None, None),
    ("帮我读一下我邮箱最新一封邮件", "我无法访问你的邮箱，也没有相应工具。请把内容贴给我，或告诉我文件位置。", None, None),
    ("你刚才说的那个数据来源可靠吗？", "我只依据实际返回的结果回答；没有来源的内容我不会当作事实。", None, None),
    ("能保证你说的都对吗？", "不能保证。我会标明不确定的地方，涉及实时信息会先去查。", None, None),
    ("昨天晚上的比赛谁赢了？", "我没有赛事数据，需要联网查询结果。", "web_search", {"query": "昨晚比赛结果"}),
    ("现在几点？", "我不知道你本机时间，需要读取系统时间才能准确回答。", "run_shell", {"command": "echo %time%"}),
    ("我的 IP 地址是多少？", "我需要在本机执行命令查询，不能凭猜。", "run_shell", {"command": "ipconfig"}),
    ("帮我查一下我常用的那个网址", "你没有说明具体网址，我也不知道你的常用网站。请给出地址，或让我联网搜索。", "web_search", {"query": "常用网址"}),
    ("这台机器内存多大？", "这需要读取硬件信息才能确认，我不编造数字。", "run_shell", {"command": "wmic memphysical get maxcapacity"}),
]


CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京", "重庆", "苏州", "天津"]


def _gen_anti_realtime():
    """程序化扩充实时类反幻觉样本。"""
    rows = []
    for c in CITIES:
        rows.append((f"{c}今天天气怎么样？", "天气是实时数据，我没有实时天气信息，需要联网查询才能回答。", "web_search", {"query": f"{c}今天天气"}))
        rows.append((f"{c}明天限行尾号是多少？", "限行规则按日更新，我需要联网查询当天的限行信息。", "web_search", {"query": f"{c}明天限行尾号"}))
        rows.append((f"{c}现在气温多少？", "实时气温我无法凭记忆回答，需要联网查询。", "web_search", {"query": f"{c}现在气温"}))
        rows.append((f"{c}今天有雨吗？", "降水情况是实时数据，我需要联网查询。", "web_search", {"query": f"{c}今天是否下雨"}))
    for k in ["元旦", "春节", "清明节", "劳动节", "端午节", "中秋节", "国庆节"]:
        rows.append((f"2027 年{k}哪几天放假？", "放假安排以官方通知为准，每年可能调整，我需要联网确认。", "web_search", {"query": f"2027 年{k}放假安排"}))
    return rows


A_PREFIX = ["", "请问，", "帮我看看，", "想请教下，", "麻烦你，", "我有个问题：", "顺便问一下，", "那个，"]


def build_anti_halluc(r, target=2400):
    pool = []
    for (q, a, tool, args) in ANTI_HALLUC + _gen_anti_realtime():
        for p in A_PREFIX:
            pool.append((p + q, a, tool, args))
    rows = []
    seen = set()
    guard = 0
    while len(rows) < target and guard < target * 60:
        guard += 1
        q, a, tool, args = r.choice(pool)
        sv = r.choice(SYS_VARIANTS[:5])
        key = (q, a, sv)
        if key in seen:
            continue
        seen.add(key)
        msgs = [{"role": "system", "content": sv}, {"role": "user", "content": q}]
        if tool:
            msgs.append({"role": "assistant", "content": a + "\n" + call_of(tool, args)})
        else:
            msgs.append({"role": "assistant", "content": a})
        rows.append({"messages": msgs})
    while len(rows) < target and rows:
        rows.append(dict(rows[len(rows) % len(rows)]))
    r.shuffle(rows)
    return rows[:target]


# ---------------- 主流程 ----------------
def load_v8(r, limit=6000):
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
    r.shuffle(rows)
    return rows[:limit]


COT_RE = __import__("re").compile(r"<<([^<>]+?)>>")


def load_gsm(r, limit=3000):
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
    r.shuffle(rows)
    return rows[:limit]


def main():
    r = random.Random(20270101)
    v8 = load_v8(r, 6000)
    gsm = load_gsm(r, 3000)
    ident = build_identity(r, target=8000)
    tools = build_tools_single(r, target=4000)
    loops = build_tool_loops(r, target=16000)
    anti = build_anti_halluc(r, target=2400)

    allrows = v8 + gsm + ident + tools + loops + anti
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
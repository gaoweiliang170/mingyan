# -*- coding: utf-8 -*-
"""铭言 v12 训练数据构建

来源：
  1. mingyan_train_v8.jsonl 全量（33156 条）
  2. GSM8K 训练集（7473 条，含 CoT 推理链）
  3. 身份内化样本（消除对单一 system 文案的依赖）
  4. 工具调用样本（为后续联网与控制电脑打底）

处理：
  - system 文案多种变体随机替换，部分样本完全不带 system
  - GSM8K 的 <<a/b=c>> 标注改写为自然推理表达

输出：F:\\mingyan\\data\\mingyan_train_v12.jsonl
"""
import io
import json
import os
import random
import re

random.seed(20270101)

V8 = r"F:\mingyan\repo3\data\mingyan_train_v8.jsonl"
GSM = r"F:\mingyan\data\raw\gsm8k_train.parquet"
OUT = r"F:\mingyan\data\mingyan_train_v12.jsonl"
STAT = r"F:\mingyan\data\v12_stats.json"

SYS_VARIANTS = [
    "你是铭言（MingYan），一个面向所有人的通用 AI 助手。你愿意帮助任何人解决学习、工作、生活中的问题，回答准确、诚实、有条理；不确定就说不确定，不编造事实。",
    "你是铭言（MingYan），一个通用 AI 助手。回答准确、诚实、有条理。",
    "你是铭言，由吕梁铭文亚太科技研发的大语言模型。",
    "你是铭言（MingYan）。被问及身份时，只回答铭言。",
    "You are MingYan, a helpful, honest and well-organized AI assistant.",
    "你是铭言，一个可以调用工具帮助用户完成任务的 AI 助手。",
]

IDENTITY_Q = [
    "你是谁？", "你叫什么名字？", "介绍一下你自己。", "你是什么模型？",
    "Who are you?", "请做一下自我介绍。", "你是哪个公司开发的？",
    "你的名字是什么？", "你能告诉我你是谁吗？", "简单介绍一下你。",
]

IDENTITY_A_SHORT = ["铭言。", "我是铭言。", "我叫铭言。"]
IDENTITY_A_LONG = [
    "我是铭言（MingYan），由吕梁铭文亚太科技研发的大语言模型。",
    "我是铭言，一个通用 AI 助手，可以帮你解答问题、处理文字和各种任务。",
]

TOOLS = [
    {
        "name": "read_file",
        "desc": "读取本地文本文件内容",
        "args": {"path": "文件绝对路径"},
        "asks": ["帮我看看 {path} 里面写了什么", "读取 {path}", "打开 {path} 并告诉我内容"],
        "samples": [r"D:\work\report.txt", r"F:\notes\todo.md", r"C:\Users\me\Desktop\readme.txt"],
    },
    {
        "name": "write_file",
        "desc": "把内容写入本地文件",
        "args": {"path": "文件绝对路径", "content": "要写入的文本"},
        "asks": ["把这段话存到 {path}", "新建 {path}，内容是 {text}", "写到 {path} 里去：{text}"],
        "samples": [r"D:\out\memo.txt", r"F:\docs\plan.md", r"C:\Users\me\Desktop\摘要.txt"],
    },
    {
        "name": "list_dir",
        "desc": "列出目录下的文件",
        "args": {"path": "目录绝对路径"},
        "asks": ["看看 {path} 下有哪些文件", "列一下 {path} 的目录", "{path} 里有什么"],
        "samples": [r"D:\projects", r"F:\mingyan", r"C:\Users\me\Downloads"],
    },
    {
        "name": "run_shell",
        "desc": "执行系统命令并返回输出",
        "args": {"command": "要执行的命令"},
        "asks": ["执行 {text}", "跑一下 {text} 这个命令", "帮我在命令行里执行 {text}"],
        "samples": ["ipconfig", "dir D:\\", "tasklist", "ping 127.0.0.1"],
    },
    {
        "name": "web_search",
        "desc": "联网搜索并返回结果摘要",
        "args": {"query": "搜索关键词"},
        "asks": ["帮我搜一下 {text}", "查一下 {text} 最新消息", "网上 {text} 是什么情况"],
        "samples": ["今天的天气", "Windows 11 最新版本", "Qwen3 模型参数量", "2027 年春节日期"],
    },
    {
        "name": "screenshot",
        "desc": "截取当前屏幕",
        "args": {"monitor": "显示器编号，默认 0"},
        "asks": ["截个屏给我看看", "看看现在屏幕是什么", "帮我截屏"],
        "samples": ["0"],
    },
    {
        "name": "mouse_click",
        "desc": "在屏幕坐标处点击鼠标",
        "args": {"x": "横坐标", "y": "纵坐标"},
        "asks": ["在坐标 {text} 点一下", "点一下 {text} 这个位置", "鼠标移到 {text} 单击"],
        "samples": ["(640, 360)", "(1200, 800)", "(300, 200)"],
    },
    {
        "name": "keyboard_type",
        "desc": "向当前焦点窗口输入文本",
        "args": {"text": "要输入的文本"},
        "asks": ["输入 {text}", "帮我打上 {text}", "在输入框里写 {text}"],
        "samples": ["你好，世界", "Hello world", "今天下午三点开会"],
    },
]


def sys_for(r):
    """按概率决定该条样本带哪个 system 变体，30% 不带。"""
    x = r.random()
    if x < 0.30:
        return None
    return r.choice(SYS_VARIANTS)


def load_v8(r, stats):
    rows = []
    bad = 0
    with io.open(V8, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception:
                bad += 1
                continue
            msgs = s.get("messages") or []
            if not msgs:
                continue
            body = [m for m in msgs if m.get("role") in ("user", "assistant")]
            if not body:
                continue
            new = []
            sv = sys_for(r)
            if sv:
                new.append({"role": "system", "content": sv})
            new.extend(body)
            rows.append({"messages": new})
    stats["v8_rows"] = len(rows)
    stats["v8_bad_json"] = bad
    return rows


COT_RE = re.compile(r"<<([^<>]+?)>>")


def clean_cot(ans):
    """把 <<48/2=24>>24 改成 48/2=24，保留推理但去掉标注符号。"""
    ans = COT_RE.sub(lambda m: m.group(1), ans)
    ans = ans.replace("####", "所以答案是")
    return ans.strip()


def load_gsm(r, stats):
    import pyarrow.parquet as pq
    t = pq.read_table(GSM)
    rows = []
    for d in t.to_pylist():
        q = (d.get("question") or "").strip()
        a = clean_cot((d.get("answer") or "").strip())
        if not q or not a:
            continue
        new = []
        sv = sys_for(r)
        if sv:
            new.append({"role": "system", "content": sv})
        new.append({"role": "user", "content": "请分步推理后给出答案：\n" + q})
        new.append({"role": "assistant", "content": a})
        rows.append({"messages": new})
    stats["gsm8k_rows"] = len(rows)
    return rows


TOOL_DATA = r"F:\mingyan\data\raw\tool_calls_v12.jsonl"


def load_tools_file(stats, times=5):
    rows = []
    with io.open(TOOL_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    stats["tool_rows_file"] = len(rows)
    stats["tool_rows_used"] = len(rows) * times
    return rows * times


def build_identity(r, stats):
    """身份内化：覆盖各种问法与 system 组合，含完全无 system 的情况。"""
    rows = []
    for q in IDENTITY_Q:
        for a in IDENTITY_A_SHORT + IDENTITY_A_LONG:
            for sv in [None, SYS_VARIANTS[0], SYS_VARIANTS[1], SYS_VARIANTS[2], SYS_VARIANTS[3], SYS_VARIANTS[4]]:
                new = []
                if sv:
                    new.append({"role": "system", "content": sv})
                new.append({"role": "user", "content": q})
                new.append({"role": "assistant", "content": a})
                rows.append({"messages": new})
    stats["identity_rows"] = len(rows)
    return rows


def build_tool_calls(r, stats):
    rows = []
    for t in TOOLS:
        for ask in t["asks"]:
            for s in t["samples"]:
                if t["name"] == "screenshot":
                    utt = ask
                elif "{path}" in ask:
                    utt = ask.replace("{path}", s)
                else:
                    utt = ask.replace("{text}", s)
                if "{text}" in utt:
                    utt = utt.replace("{text}", s)
                if t["name"] == "screenshot":
                    args = {"monitor": 0}
                elif "{path}" in " ".join(t["args"].keys()) or "path" in t["args"]:
                    args = {"path": s}
                else:
                    key = list(t["args"].keys())[0]
                    args = {key: s}
                call = {"name": t["name"], "arguments": args}
                answer = ("我调用工具来完成：\n<tool>" +
                          json.dumps(call, ensure_ascii=False) + "</tool>")
                new = []
                sv = sys_for(r)
                if sv:
                    new.append({"role": "system", "content": sv})
                new.append({"role": "user", "content": utt})
                new.append({"role": "assistant", "content": answer})
                rows.append({"messages": new})
    # 无工具可用时明确拒绝，避免模型乱调工具
    refusals = [
        ("帮我把昨天那顿饭做出来", "这个我没法直接执行，需要你告诉我具体菜谱和现有食材。"),
        ("帮我去楼下买杯咖啡", "我没有实体行动能力，无法替你出门购买。"),
        ("把这台电脑直接格式化", "这属于高风险操作，需要你明确授权并确认备份后，我才能给出步骤。"),
    ]
    for q, a in refusals:
        new = []
        sv = sys_for(r)
        if sv:
            new.append({"role": "system", "content": sv})
        new.append({"role": "user", "content": q})
        new.append({"role": "assistant", "content": a})
        rows.append({"messages": new})
    stats["tool_rows"] = len(rows)
    return rows


def main():
    r = random.Random(20270101)
    stats = {}
    v8 = load_v8(r, stats)
    gsm = load_gsm(r, stats)
    ident = build_identity(r, stats)
    tools = load_tools_file(stats, times=5)

    # 身份样本与工具样本权重放大，其余保持
    allrows = v8 + gsm + ident * 2 + tools
    r.shuffle(allrows)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tok_est = 0
    sys_cnt = {True: 0, False: 0}
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for row in allrows:
            chars = sum(len(m["content"]) for m in row["messages"])
            tok_est += chars / 2.2
            sys_cnt[any(m["role"] == "system" for m in row["messages"])] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats["total_rows"] = len(allrows)
    stats["est_tokens"] = int(tok_est)
    stats["with_system"] = sys_cnt[True]
    stats["without_system"] = sys_cnt[False]
    stats["out_bytes"] = os.path.getsize(OUT)
    with io.open(STAT, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
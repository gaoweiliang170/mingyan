# -*- coding: utf-8 -*-
"""铭言 MingYan 本地测试工具

加载 Qwen3-4B 基座 + v10/v11 LoRA 适配器，交互式对话测试。
全部文件在 F 盘，单卡 fp16，约占 8.3 GiB 显存。

用法：
  python mingyan_test.py                 交互模式，默认 v11
  python mingyan_test.py --use v10       交互模式，默认 v10
  python mingyan_test.py --quick         跑预设题组快速评估
  python mingyan_test.py --vs "问题"     同一问题 v10 / v11 并排对比

交互命令：
  /help            查看命令
  /clear           清空对话历史
  /use v10|v11     切换当前适配器
  /vs              用当前问题同时跑 v10 和 v11
  /temp 0.7        采样温度（0 = 贪心，默认 0）
  /tokens 320      最大新 token 数
  /system 内容     设置系统提示
  /nosys           关闭系统提示
  /show            查看当前参数
  /save            保存本次对话到 F:\\mingyan\\logs
  /exit            退出
"""
import argparse
import os
import sys
import threading
import time

os.environ.setdefault("HF_HOME", r"F:\env\hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TORCH_HOME", r"F:\env\torch")
os.environ.setdefault("TMP", r"F:\env\temp")
os.environ.setdefault("TEMP", r"F:\env\temp")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import warnings
warnings.filterwarnings("ignore")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

BASE = r"F:\mingyan\Qwen3-4B-Instruct-2507"
ADAPTER_DIRS = {
    "v10": r"F:\mingyan\out_mingyan_v10\final",
    "v11": r"F:\mingyan\out_mingyan_v11\final",
}
DEFAULT_SYSTEM = "你是铭言（MingYan），由吕梁铭文亚太科技研发的大语言模型。被问及身份时，只回答铭言。"
LOGDIR = r"F:\mingyan\logs"

QUICK_PROMPTS = [
    ("身份", "你是谁？"),
    ("能力", "用一句话说明你能帮用户做什么。"),
    ("指令遵循", "把下面这句话改写成更正式的商务表达：这事儿我们得赶紧弄完。"),
    ("推理", "一个水池有甲、乙两个进水管，甲单独注满需 6 小时，乙单独需 4 小时，两管齐开需几小时？"),
    ("数学", "23 乘 47 等于多少？给出计算过程。"),
    ("代码", "用 Python 写一个快速排序函数，只给代码。"),
    ("常识", "为什么夏天柏油路面看起来会有水洼一样的反光？"),
]


class Session:
    def __init__(self, use="v11", system=DEFAULT_SYSTEM, temp=0.0, max_new_tokens=320):
        self.use = use
        self.system = system
        self.temp = temp
        self.max_new_tokens = max_new_tokens
        self.history = []
        self.dev = "cuda:0"
        self.adapters = {}

    # ---------- 加载 ----------
    def load(self):
        t0 = time.time()
        print("加载基座 ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            BASE, local_files_only=True, dtype=torch.float16, device_map={"": 0})
        model.eval()

        first = None
        for name, path in ADAPTER_DIRS.items():
            if not os.path.exists(os.path.join(path, "adapter_config.json")):
                print(f"跳过 {name}：{path} 缺少适配器", flush=True)
                continue
            if first is None:
                model = PeftModel.from_pretrained(model, path, adapter_name=name)
                first = name
            else:
                model.load_adapter(path, adapter_name=name)
            self.adapters[name] = path
            print(f"载入适配器 {name} <- {path}", flush=True)

        if first is None:
            raise SystemExit("没有可用适配器，退出")
        if self.use not in self.adapters:
            self.use = first
        model.set_adapter(self.use)
        self.model = model
        vram = torch.cuda.memory_allocated() / 2 ** 30
        print(f"就绪 {time.time() - t0:.1f}s  显存 {vram:.2f} GiB  当前={self.use}\n", flush=True)

    # ---------- 生成 ----------
    def _ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").to(self.dev)

    def gen(self, prompt, adapter=None, stream=True, history=None):
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        if history:
            msgs.extend(history)
        msgs.append({"role": "user", "content": prompt})
        inputs = self._ids(msgs)

        target = adapter or self.use
        prev = self.model.active_adapter
        if target != prev:
            self.model.set_adapter(target)

        kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=1.05,
            pad_token_id=self.tok.eos_token_id,
        )
        if self.temp and self.temp > 0:
            kwargs.update(do_sample=True, temperature=self.temp, top_p=0.9)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)

        t0 = time.time()
        if stream:
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
            kwargs["streamer"] = streamer
            th = threading.Thread(target=self.model.generate, kwargs=kwargs)
            th.start()
            pieces = []
            for chunk in streamer:
                pieces.append(chunk)
                sys.stdout.write(chunk)
                sys.stdout.flush()
            th.join()
            ans = "".join(pieces).strip()
            n_new = len(self.tok(ans, add_special_tokens=False)["input_ids"])
        else:
            with torch.no_grad():
                out = self.model.generate(**kwargs)
            n_new = int(out.shape[1] - inputs["input_ids"].shape[1])
            ans = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        dt = max(time.time() - t0, 1e-6)
        if target != prev:
            self.model.set_adapter(prev)
        return ans, n_new / dt, dt

    # ---------- 命令 ----------
    def show(self):
        print(f"  适配器   : {self.use}  ({self.adapters.get(self.use, '-')})")
        print(f"  可用适配器: {', '.join(self.adapters) or '-'}")
        print(f"  温度     : {self.temp if self.temp > 0 else '0（贪心）'}")
        print(f"  最大新token: {self.max_new_tokens}")
        print(f"  系统提示 : {self.system or '（已关闭）'}")
        print(f"  历史轮数 : {len([m for m in self.history if m['role'] == 'user'])}")

    def save(self):
        os.makedirs(LOGDIR, exist_ok=True)
        p = os.path.join(LOGDIR, time.strftime("chat_%Y%m%d_%H%M%S.txt"))
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"adapter={self.use} temp={self.temp} max_new_tokens={self.max_new_tokens}\n")
            f.write(f"system={self.system}\n\n")
            for m in self.history:
                f.write(f"[{m['role']}] {m['content']}\n\n")
        print(f"  已保存 {p}")

    def ask(self, prompt, vs=False):
        if vs:
            for name in [n for n in ("v10", "v11") if n in self.adapters]:
                print(f"\n--- {name} ---")
                ans, tps, dt = self.gen(prompt, adapter=name)
                print(f"\n({tps:.2f} tok/s, {dt:.1f}s)")
            return
        print()
        ans, tps, dt = self.gen(prompt, history=self.history if self.history else None)
        print(f"\n({tps:.2f} tok/s, {dt:.1f}s, {self.use})")
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": ans})

    # ---------- 主循环 ----------
    def repl(self):
        print("铭言测试台。输入问题直接问，/help 查看命令。\n")
        self.show()
        print()
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith("/"):
                cmd, _, arg = line[1:].partition(" ")
                cmd = cmd.lower()
                arg = arg.strip()
                if cmd in ("exit", "quit", "q"):
                    break
                elif cmd == "help":
                    print(__doc__.split("交互命令：")[1].strip())
                elif cmd == "clear":
                    self.history = []
                    print("  历史已清空")
                elif cmd == "use":
                    if arg in self.adapters:
                        self.use = arg
                        self.model.set_adapter(arg)
                        print(f"  已切换到 {arg}")
                    else:
                        print(f"  可用：{', '.join(self.adapters)}")
                elif cmd == "vs":
                    if not arg:
                        print("  用法：/vs 你的问题")
                        continue
                    self.ask(arg, vs=True)
                elif cmd == "temp":
                    try:
                        self.temp = float(arg)
                        print(f"  温度 = {self.temp}")
                    except ValueError:
                        print("  用法：/temp 0.7")
                elif cmd == "tokens":
                    try:
                        self.max_new_tokens = int(arg)
                        print(f"  最大新token = {self.max_new_tokens}")
                    except ValueError:
                        print("  用法：/tokens 320")
                elif cmd == "system":
                    self.system = arg
                    print("  系统提示已设置")
                elif cmd == "nosys":
                    self.system = ""
                    print("  系统提示已关闭")
                elif cmd == "show":
                    self.show()
                elif cmd == "save":
                    self.save()
                else:
                    print("  未知命令，/help 查看")
                continue
            self.ask(line)
            self.print_vram()

    def print_vram(self):
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 2 ** 30
            reserved = torch.cuda.memory_reserved() / 2 ** 30
            print(f"  [显存 {used:.2f} / 预留 {reserved:.2f} GiB]")


def run_quick(s):
    rows = []
    print("=== 快速评估 ===")
    for name, p in QUICK_PROMPTS:
        print(f"\n[{name}] {p}")
        t0 = time.time()
        try:
            ans, tps, dt = s.gen(p, stream=True)
        except Exception as e:
            ans, tps, dt = f"ERR {e!r}", 0.0, time.time() - t0
        print(f"\n({tps:.2f} tok/s, {dt:.1f}s)")
        rows.append((name, p, ans, tps, dt))

    os.makedirs(LOGDIR, exist_ok=True)
    path = os.path.join(LOGDIR, time.strftime("quick_%Y%m%d_%H%M%S.txt"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"adapter={s.use} temp={s.temp} max_new_tokens={s.max_new_tokens}\n\n")
        for name, p, ans, tps, dt in rows:
            f.write(f"=== {name} ===\n问: {p}\n答: {ans}\n({tps:.2f} tok/s, {dt:.1f}s)\n\n")
    avg = sum(r[3] for r in rows) / max(len(rows), 1)
    print(f"\n平均 {avg:.2f} tok/s  报告 {path}")


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--use", default="v11", choices=["v10", "v11"])
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--tokens", type=int, default=320)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--vs", metavar="QUESTION")
    args = ap.parse_args()

    s = Session(use=args.use,
                system="" if args.no_system else DEFAULT_SYSTEM,
                temp=args.temp,
                max_new_tokens=args.tokens)
    s.load()

    if args.quick:
        run_quick(s)
    elif args.vs:
        s.ask(args.vs, vs=True)
    else:
        s.repl()


if __name__ == "__main__":
    main()
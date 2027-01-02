# -*- coding: utf-8 -*-
"""铭言自研底座 · 分词器验收

按 docs/02-tokenizer.md 第6节：
  1) 压缩率：中文汉字/token、英文字符/token
  2) 往返无损 decode(encode(x)) == x
  3) 特殊 token 单 token 断言
  4) 与 Qwen 主线分词器对比
"""
import io
import json
import os
import sys

os.environ.setdefault("HF_HOME", r"F:\env\hf")

ROOT = r"F:\mingyan\foundation"
TJ = os.path.join(ROOT, "tokenizer", "tokenizer.json")
REPORT = os.path.join(ROOT, "runs", "tokenizer", "eval_report.json")

SPECIALS = ["<pad>", "<bos>", "<eos>", "<tool>", "</tool>", "<think>", "</think>",
            "<tool_result>", "</tool_result>", "<system>", "</system>",
            "<user>", "</user>", "<assistant>", "</assistant>", "<|endoftext|>"]

ZH = [
    "今天天气不错，适合出去走走。",
    "请把这份报告整理成三段，分别写结论、依据和风险。",
    "铭言是一个面向所有人的通用人工智能助手。",
    "双卡 Tesla P100 各十六个吉字节显存，训练时几乎跑满。",
    "他昨晚加班到十一点，把训练脚本的参数调到了最优。",
    "这个方案的风险在于显存占用接近上限，需要留出余量。",
    "会议决定下周五之前完成接口联调与回归测试。",
    "我们在分词器里预留了工具调用标记，保证它们是单个 token。",
    "模型训练到第六百八十步，损失函数稳定在二点一附近。",
    "如果你不确定，就说不确定，不要编造事实。",
    "北京、上海、广州、深圳、杭州、成都都是常见的测试城市名。",
    "请把这句话翻译成英文，并保留原有的编号格式。",
    "预算一百二十万，分三期支付，首期款在合同签署后十日内到账。",
    "他的研究方向是分布式训练与推理加速。",
    "这批数据的质量问题包括重复、乱码和模板化严重。",
    "我们需要一个可复现的评测流程，而不是凭感觉判断好坏。",
    "把文件保存到 F 盘的指定目录，不要写到其他盘符。",
    "深度学习模型的参数量与效果并不总是正相关。",
    "请总结上面这段对话的要点，用三点说明。",
    "自研底座的路线是先掌握分词器，再逐步扩大模型规模。",
]

EN = [
    "The quick brown fox jumps over the lazy dog.",
    "Please summarize the following document into three bullet points.",
    "Distributed training across two GPUs requires careful memory management.",
    "This tokenizer is trained with byte-level BPE and a 32768 vocabulary.",
    "We evaluated the model on reasoning, tool calling, and factuality.",
    "The training loss decreased steadily after the warmup phase.",
    "If you are not sure about the answer, say so instead of guessing.",
    "Load the adapter from the local directory and set it as current.",
    "He said that the checkpoint was saved every two hundred steps.",
    "Compression ratio is measured in characters per token.",
    "The scheduled task runs the pipeline after the previous job finishes.",
    "Latency and throughput are the two key metrics for inference.",
    "Please make sure the temporary files are written to the designated disk.",
    "Our approach combines retrieval with a small language model.",
    "Quantization reduces memory usage at the cost of some accuracy.",
    "The evaluation suite covers identity, tool use, and safety.",
    "We need a deterministic decoding mode for reproducible results.",
    "The adapter was merged into the base weights before export.",
    "Data quality matters more than data quantity in most cases.",
    "Run the smoke test first, then start the full training job.",
]

CODE = [
    "def forward(self, x):\n    return self.norm(x + self.attn(x))\n",
    '{"name": "read_file", "arguments": {"path": "D:\\\\work\\\\report.txt"}}',
    "for step, batch in enumerate(loader):\n    loss = model(**batch).loss\n",
    "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits",
    "SELECT id, name FROM users WHERE created_at >= '2027-01-01' LIMIT 10;",
]


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TJ)

    res = {"tokenizer": TJ, "vocab_size": tok.get_vocab_size()}

    # 1) 压缩率
    zh_chars = sum(len(s) for s in ZH)
    zh_tokens = sum(len(tok.encode(s).ids) for s in ZH)
    en_chars = sum(len(s) for s in EN)
    en_tokens = sum(len(tok.encode(s).ids) for s in EN)
    code_chars = sum(len(s) for s in CODE)
    code_tokens = sum(len(tok.encode(s).ids) for s in CODE)

    res["compression"] = {
        "zh_chars_per_token": round(zh_chars / zh_tokens, 3),
        "en_chars_per_token": round(en_chars / en_tokens, 3),
        "code_chars_per_token": round(code_chars / code_tokens, 3),
        "zh_samples": len(ZH), "en_samples": len(EN), "code_samples": len(CODE),
    }

    # 2) 往返无损
    bad = []
    for s in ZH + EN + CODE:
        if tok.decode(tok.encode(s).ids) != s:
            bad.append(s[:40])
    res["roundtrip"] = {"total": len(ZH) + len(EN) + len(CODE), "failed": len(bad),
                        "examples": bad[:5]}

    # 3) 特殊 token 单 token
    sp = {}
    for t in SPECIALS:
        n = len(tok.encode(t, add_special_tokens=False).ids)
        sp[t] = n
    res["special_tokens"] = sp
    res["special_all_single"] = all(v == 1 for v in sp.values())

    # 4) 与 Qwen 对比
    try:
        from transformers import AutoTokenizer
        q = AutoTokenizer.from_pretrained(r"F:\mingyan\Qwen3-4B-Instruct-2507",
                                          local_files_only=True)
        q_zh = sum(len(q(s, add_special_tokens=False)["input_ids"]) for s in ZH)
        q_en = sum(len(q(s, add_special_tokens=False)["input_ids"]) for s in EN)
        res["compare_qwen"] = {
            "zh_tokens_mine": zh_tokens, "zh_tokens_qwen": q_zh,
            "en_tokens_mine": en_tokens, "en_tokens_qwen": q_en,
            "zh_ratio_qwen_over_mine": round(q_zh / max(zh_tokens, 1), 3),
            "en_ratio_qwen_over_mine": round(q_en / max(en_tokens, 1), 3),
        }
    except Exception as e:
        res["compare_qwen"] = {"error": repr(e)}

    # 5) 判定
    c = res["compression"]
    checks = {
        "zh>=1.6": c["zh_chars_per_token"] >= 1.6,
        "en>=3.5": c["en_chars_per_token"] >= 3.5,
        "roundtrip_100%": res["roundtrip"]["failed"] == 0,
        "specials_single": res["special_all_single"],
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "PARTIAL"

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with io.open(REPORT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
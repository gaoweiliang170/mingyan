# -*- coding: utf-8 -*-
"""铭言自研底座 · 模型配置

阶段划分见 docs/04-roadmap.md。所有配置均为纯 Python dataclass，
不依赖 transformers，便于后续独立演进。
"""
from dataclasses import dataclass, asdict, field


@dataclass
class MingYanConfig:
    # 词表
    vocab_size: int = 32768
    # 结构
    d_model: int = 384
    n_layer: int = 8
    n_head: int = 6
    n_kv_head: int = 2          # GQA，n_head 必须能被 n_kv_head 整除
    d_ff: int = 1024            # SwiGLU 中间维
    max_seq_len: int = 1024
    # 正则与初始化
    dropout: float = 0.0
    rope_base: float = 10000.0
    init_std: float = 0.02
    tie_embeddings: bool = True
    norm_eps: float = 1e-6
    # 特殊 token
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    tool_open_id: int = 3       # <tool>
    tool_close_id: int = 4      # </tool>
    think_open_id: int = 5      # <think>
    think_close_id: int = 6     # </think>

    def __post_init__(self):
        assert self.d_model % self.n_head == 0, "d_model 必须能被 n_head 整除"
        assert self.n_head % self.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除"
        assert (self.d_model // self.n_head) % 2 == 0, "head_dim 必须为偶数（RoPE 要求）"

    @property
    def head_dim(self):
        return self.d_model // self.n_head

    def to_dict(self):
        return asdict(self)


# 三档规模，对应路线图的 S1 / S2 / S3
S1 = MingYanConfig()                                              # ~25M
S2 = MingYanConfig(d_model=640, n_layer=12, n_head=10, n_kv_head=2, d_ff=1792)   # ~85M
S3 = MingYanConfig(d_model=896, n_layer=16, n_head=14, n_kv_head=2, d_ff=2560,
                   max_seq_len=2048)                              # ~200M

PRESETS = {"S1": S1, "S2": S2, "S3": S3}


def get_config(name="S1"):
    if name not in PRESETS:
        raise KeyError(f"未知规模 {name}，可选 {list(PRESETS)}")
    return PRESETS[name]
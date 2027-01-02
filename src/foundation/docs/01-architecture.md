# 底座架构设计

## 总体形态

decoder-only 自回归 Transformer，与主流大模型同构，但每个模块都保留可替换接口，便于在 P100 上做架构实验。

```
输入 token ids
  -> Token Embedding
  -> N x Block
       RMSNorm
       Self-Attention (GQA 可选)
       RMSNorm
       FFN (SwiGLU)
  -> Final RMSNorm
  -> LM Head (与 embedding 绑权可选)
  -> logits
```

## 关键技术选择与理由

| 模块 | 选择 | 理由 |
|---|---|---|
| 归一化 | RMSNorm（前置） | 比 LayerNorm 快、显存省，训练稳定 |
| 激活 | SwiGLU | 同参数量下效果优于 GELU MLP |
| 位置编码 | RoPE（旋转位置编码） | 支持长度外推，无需额外参数 |
| 注意力 | 标准 MHA，预留 GQA 开关 | P100 无 FlashAttention，GQA 可降 KV Cache 显存 |
| 偏置项 | 全部去掉 | 减少参数与显存，主流做法 |
| 词表 | 自研分词器（32k-48k） | 中文优先，工具标记单 token |

## P100 适配要点

P100（sm_60，16 GB）有几个硬约束，架构必须迁就：

1. **无原生 bf16**：训练与推理统一 fp16，配静态 loss scale 或动态降档。
2. **无 Tensor Core 加速**：fp16 算力约 19 TFLOPS，理论值低，靠减少无效计算（去 bias、去 dropout）弥补。
3. **无 FlashAttention**：注意力走 PyTorch 原生 SDPA 的 memory-efficient 后端，或手写分块注意力。
4. **显存 16 GB**：50M 参数模型 + 序列 1024 + batch 32 约 8 GB，留足余量做实验。

## 参数量规划

| 阶段 | d_model | layers | heads | 参数量 | 显存估算（seq 1024, bs 16） |
|---|---|---|---|---|---|
| S1 | 512 | 8 | 8 | ~25M | 3.5 GB |
| S2 | 768 | 12 | 12 | ~85M | 7 GB |
| S3 | 1024 | 16 | 16 | ~200M | 13 GB |

从 S1 起步，跑通后再放大。不自研 4B 级别训练——那需要多卡 A100 与数周时间，不现实。

## 与 Qwen 基座的差异点（有意为之）

1. **词表更小**：Qwen 15 万词表，中文切分过细；自研目标 32k-48k，中文常用字词尽量单 token。
2. **工具标记内置**：`<tool>`、`</tool>`、`<tool_result>` 作为独立 token，避免多 token 拼接导致的生成不稳定。
3. **身份前置**：把「铭言」相关表述在预训练语料中高频出现，而不是靠指令微调外挂。

## 待定问题

- 是否需要 MoE？P100 无专家并行经验，初期不做。
- 是否做长上下文（>8k）？RoPE 已支持，但 P100 显存不够，暂定 2048 上限。
- 词表规模最终定多少？等阶段 1 分词器实验给出数据。
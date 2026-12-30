---
base_model:
- ""
---
# MingYan-4B（开发版 · 仅研究对照）

> **状态：训练中版本，不对外发布，禁止商用。**
> 本仓库当前只存放 LoRA 适配器与说明，完整合并权重待 v6 通过验收后再上传。

## 基本信息

| 项 | 值 |
|---|---|
| 名称 | 铭言 MingYan-4B |
| 底座 | `Qwen3-4B-Instruct-2507`（原生上下文 262,144 tokens） |
| 微调方式 | LoRA，rank 32 / alpha 64 / dropout 0.05 |
| 训练样本 | 8721 条，3 epoch |
| 适配器大小 | 253 MB |
| 出品方 | 吕梁铭文亚太科技 |

## ⚠️ 已知缺陷（请务必阅读）

1. **身份失效**
   问"你是谁"会回答"我是 Qwen，由阿里云研发的超大规模语言模型"。
   原因：通用指令语料占 87%（7617/8721），提及"铭言"的样本仅 40 条（0.09%），
   其中"你是谁 / 我是铭言"的问法只有 8 条重复，身份设定被通用分布覆盖。

2. **服务口径不一致**
   模型自述上下文 32768，底座原生为 262144；而线上服务端实际限制为 2048。
   三者不一致，对外描述必须以服务实际能力为准。

## ⚠️ 许可证风险（决定性）

训练集包含 `alpaca-gpt4-data-zh`，平台标注许可为 **CC BY-NC 4.0**，
其中 **NC（NonCommercial）即禁止商业使用**。

因此本版本的任何衍生权重（含本适配器与后续合并权重）**不得用于任何商业用途**。
仓库保持私有，仅作研究对照与缺陷复现，不作商品、不作交付物。

## 修复路线（v6）

| 项 | v5 | v6 目标 |
|---|---|---|
| 通用语料 | alpaca-gpt4-data-zh（CC BY-NC） | COIG-CQIA / firefly-train-1.1M（均为 Apache-2.0） |
| 身份承载 | 问答对堆叠 | 训练与推理逐字一致的 system 前缀 |
| 身份样本 | 40 条 | 200+ 条，覆盖 12–20 种问法，含否定样本 |
| 事实口径 | 自述 32768 | 与服务端实际限制一致 |
| 验收 | 单条自检 | 两种加载方式 + 盲测 + 否定测试 + 事实核对 + 通用能力对比 |

v6 五条验收全部通过后，才发布公开仓库与完整权重。

## 使用方式

本仓库仅含适配器，需配合底座 `Qwen3-4B-Instruct-2507` 加载：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "gaoweiliang170/MingYan-4B")
```

## 版本台账

完整谱系、超参与废弃清单见训练侧 `VERSIONS.md`。


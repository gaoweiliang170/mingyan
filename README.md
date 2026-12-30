# 铭言 MingYan

面向所有人的通用 AI 助手 **铭言（MingYan）** 的训练源码、数据集与模型产物归档。

- 基座模型：`Qwen3-4B-Instruct-2507`（可通过 ModelScope 重新拉取，本仓库不重复存储底座权重）
- 微调方式：LoRA（r=32 / alpha=64 / dropout=0.05）
- 训练框架：transformers 4.51.3 + peft 0.22.0 + torch 2.5.1+cu124

## 目录结构

```
src/          训练、数据构建、评估、推理与 RAG 服务源码
  train_v5.sh            v5 训练启动脚本
  train_v6.py            v6 训练脚本
  train_v7.py            v7/v8 通用训练脚本（DATA/OUT/CACHE_TAG 环境变量覆盖）
  build_v5.py            v5 数据构建
  build_v6.py            v6 数据构建
  build_v7.py            v7/v8 数据构建（firefly 按类型配额抽样）
  pick_v8.py             v8 数据精选
  build_index.py         RAG 索引构建
  eval_v6.py / eval_v7.py 模型评估
  infer_v5_test.py       推理测试
  rag_server.py          RAG 服务
  dl_4b.py               基座模型下载
  docs/                  产品与服务文档
  MODEL_CARD.md          模型卡
  VERSIONS.md            版本记录
  ENV_README.md          环境说明

data/         训练数据集（单文件 100MB 以内，已直接入库）
  mingyan_train_v5.jsonl   8,721 条
  mingyan_train_v6.jsonl   v6 数据集
  mingyan_train_v8.jsonl   79,320 条
  mingyan_sft.jsonl / mingyan_sft_v3.jsonl   早期 SFT 语料
  daily_chat.jsonl         日常闲聊语料

model_configs/v5-merged/   v5 合并模型的配置与 tokenizer（权重见 Release）
adapters/v5-lora/          v5 LoRA 适配器配置
```

## 大文件（见 Release `v1.0-models`）

GitHub 单文件上限 100MB、单 Release 资产上限 2GB，以下文件已存放在 Release 资产中，超限部分已分卷。

| 资产 | 大小 | 说明 |
|---|---|---|
| `mingyan_train_v7.jsonl` | 148.4 MB | v7 训练数据 |
| `firefly-part-01.bin` ~ `firefly-part-02.bin` | 约 1.09 GB | firefly 原始语料（分卷） |
| `v5-lora-adapter_model.safetensors` | 252.1 MB | v5 LoRA 适配器权重 |
| `v5merged-00001-part-*.bin` | 约 4.99 GB | v5 合并权重 00001 分卷 |
| `v5merged-00002-part-*.bin` | 约 3.05 GB | v5 合并权重 00002 分卷 |

### 分卷合并

```bash
# firefly 原始语料
cat firefly-part-*.bin > firefly-train-1.1M.jsonl

# v5 合并模型权重（还原原始文件名后，放到 model_configs/v5-merged/ 即可加载）
cat v5merged-00001-part-*.bin > model-00001-of-00002.safetensors
cat v5merged-00002-part-*.bin > model-00002-of-00002.safetensors

# 校验
sha256sum model-00001-of-00002.safetensors model-00002-of-00002.safetensors
```

合并完成后目录应为：

```
v5-merged/
  config.json
  generation_config.json
  model.safetensors.index.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  tokenizer.json
  tokenizer_config.json
  chat_template.jinja
```

## 训练环境

本仓库全部实验在 Ubuntu 22.04 / RTX 4080 SUPER（32GB）/ Python 3.11.11 上完成。

v8 训练参数：

```bash
DATA=/hy-tmp/mingyan/data/mingyan_train_v8.jsonl OUT=/hy-tmp/mingyan/out_mingyan_v8 CACHE_TAG=v8 BS=5 GA=1 EPOCHS=1 MAXLEN=1536 LR=1.5e-4 CPU_THREADS=24 OMP_NUM_THREADS=24 GRAD_CKPT=1 GCKPT_SKIP=0 python3 -u train_v7.py
```

## 版本记录

| 版本 | 数据量 | 关键参数 | train_loss | token_acc | 备注 |
|---|---|---|---|---|---|
| v4 | 2,588 条 | 648 步 | 1.386 | 0.6441 | 早期验证 |
| v5 | 8,721 条 | bs2×ga2, lr 1e-4, maxlen 1024, 1091 步 | 1.361 | 0.5657 | 已知缺陷：身份对齐不足 |
| v8 | 79,320 条 | bs5, lr 1.5e-4, maxlen 1536, 2419 步 | 训练中 | — | 身份语料 52 条 + 闲聊 64 条 + firefly 配额抽样 |

## 说明

- 本仓库为私有归档，包含训练数据与模型产物。
- 底座 `Qwen3-4B-Instruct-2507` 未纳入版本库，可用 `src/dl_4b.py` 或 ModelScope 重新下载。
- 若只需推理，建议使用 LoRA 适配器 + 底座的方式加载，无需下载完整合并权重。

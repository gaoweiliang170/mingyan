# 03 · 训练方案

自研底座的训练链路设计。与主线（Qwen3-4B + LoRA）并行、互不干扰，
自研线只使用 CPU 或 GPU 空闲窗口，绝不抢占主线训练资源。

## 1. 硬件约束

| 项 | 值 | 影响 |
|---|---|---|
| GPU | 2 × Tesla P100-PCIE-16GB（sm_60） | 无 bf16、无 Tensor Core |
| 精度 | fp16 + 静态 loss scale | 不自带 GradScaler 依赖时可手写 |
| 显存 | 15.9 GB/卡 | S1/S2 全参数训练可达 |
| CPU | 48 核 / 128 GB | 数据管道与 CPU 侧优化器可行 |

设计原则：不依赖 flash-attn、不用 bf16、不用 `torch.compile`（P100 收益低且易崩）。

## 2. 主线冲突规避

- 主线 v10–v13 训练长期占用双卡，自研阶段的 0 与 1 一律 CPU 执行。
- 阶段 2 起（25M 预训练）需要 GPU 时，通过检测 `nvidia-smi` 空闲再启动，或在主线训练间隙排队。
- 所有缓存、日志、产物落在 F 盘，不用 C 盘。

## 3. 训练阶段

| 阶段 | 规模 | 数据 | 目标 | 资源 |
|---|---|---|---|---|
| 0 | S1 25M | 合成 | 链路打通、loss 下降 | CPU |
| 1 | — | 语料 | BPE 32000 词表 | CPU |
| 2 | S1 25M | 2–5 B token | 预训练，验证底座质量 | 单卡/双卡 |
| 3 | S1 25M | 指令 + 工具样本 | SFT，含 `<tool>` 格式 | 单卡 |
| 4 | S1 25M | 评测集 | 与主线对照 | 单卡 |

## 4. 超参数基线（S1 25M）

```yaml
optimizer: AdamW(betas=(0.9, 0.95), weight_decay=0.01)
lr: 6e-4                 # 25M 尺度
scheduler: cosine, warmup 2% , min_lr 0.05 * peak
batch_tokens: 131072     # 约 4 卡步累积；单卡可降为 32768
seq_len: 1024
grad_clip: 1.0
dtype: fp16 + static loss scale(初始 256)
checkpoint: 每 500 步 + 训练结束
```

显存估算（S1，seq 1024，micro batch 4）：参数 25M × 2B = 50 MB，激活约 1.2 GB，
优化器状态（AdamW fp32）约 200 MB，合计 < 2 GB，单卡可放大 batch。

## 5. 数值稳定性

P100 fp16 动态范围窄，必须处理：

1. 静态 loss scale，初始 256，连续 1000 步无 inf 时 ×2，出现 inf 时 ÷2 并跳过该步。
2. RMSNorm 内部升到 fp32 计算（已在 `mingyan_lm.py` 实现），避免 fp16 下溢出。
3. 残差分支输出层按 `1/sqrt(2 * n_layer)` 缩放初始化。
4. 每步检查 `loss`、`grad_norm` 是否 finite，异常立即回滚到上一 checkpoint。

## 6. 数据管道

- 预打包：离线把语料切成定长 token 块，存 `.npy`（`uint16` 足够覆盖 32K 词表）。
- 加载：多进程 mmap 读取，避免每步解码。
- 采样：按语料权重做温度采样（T=2.0）防止单一来源过采样。

## 7. 评测

| 维度 | 指标 | 通过线 |
|---|---|---|
| 语言建模 | 验证集 loss / ppl | S1 在自有语料 ppl < 25 |
| 记忆能力 | 5 段短文复述 | 关键实体命中 ≥ 60% |
| 工具格式 | `<tool>{json}</tool>` 生成合法率 | ≥ 95% |
| 身份一致性 | 无 system 提示时自称「铭言」 | 100% |
| 反幻觉 | 未知事实回答「不知道/无法确认」 | ≥ 80% |

阶段 4 的对照对象是主线 v13，用于判断自研架构方向是否正确，不追求追平 4B 模型。

## 8. 待办

- [ ] `src/train/pretrain.py`：预训练主循环（含静态 loss scale、checkpoint）
- [ ] `src/train/data_pipeline.py`：打包与 mmap 加载
- [ ] `src/train/sft.py`：指令微调，含工具与思考标记样本
- [ ] `src/eval/eval_main.py`：上表五项评测
- [x] `src/train/smoke_test.py`：阶段 0 链路验证
# 铭言模型版本台账

## 当前生产版本
| 项 | 值 |
|---|---|
| 版本号 | mingyan-v5 |
| 统一入口 | /root/mingyan/models/mingyan-v5-4b（软链 → out_mingyan_v5/merged） |
| 形态 | 全参数合并版（可直接 inference / 部署） |
| 底座 | Qwen3-4B-Instruct-2507 |
| 底座路径 | /root/mingyan/.cache/models/Qwen--Qwen3-4B-Instruct-2507/snapshots/master |
| 体积 | 7.6G（2 个 safetensors 分片） |
| 微调方式 | bf16 LoRA，rank 32 / alpha 64 / dropout 0.05，target_modules 7 个 |
| 合并日期 | 2026-12-29 |

## LoRA 适配器（增量权重）
| 项 | 值 |
|---|---|
| 稳定入口 | /root/mingyan/adapters/current（软链 → adapters/v5-lora） |
| 实际路径 | /root/mingyan/adapters/v5-lora |
| 体积 | 253M |
| 说明 | optimizer 状态已清除，如需断点续训需重建 |

## 训练记录
- 运行目录：/root/mingyan/out_mingyan_v5/train-run-20261229（args.json、logging.jsonl）
- 训练日志：/root/mingyan/train_v5.log
- 状态文件：/root/mingyan/status_v5.json
- 训练集：/root/mingyan/data/mingyan_train_v5.jsonl（8721 条）
- 超参：max_length 1024 / lr 1e-4 / bs2×ga4 / 1 epoch / 1091 step / 28m33s / train_loss 1.361 / token_acc 0.5657

## 配套组件
| 用途 | 路径 | 体积 |
|---|---|---|
| RAG 向量模型 | /root/mingyan/models/bge | 184M |
| 通用中文指令集 | /root/mingyan/.cache/datasets | 165M |

## 已废弃并清理（2026-12-29）
v1(out_mingyan, 1.5B) / v2(out_v2) / v3(out_v3) / v4(out_mingyan_v4) / out_auto / out_resume / out_smoke，
以及 pip 缓存、modelscope 缓存、Qwen2-1.5B 权重、遗留 tar.gz 打包、v5 中间检查点 checkpoint-800。
旧脚本与旧日志共 28 个文件归档至 archive/legacy-20261229/。合计释放约 32G，磁盘可用由 22G 升至 53G。

## 已确认缺陷（2026-12-29 复核，严重）
**身份设定未生效。** 对 merged 模型与「底座+LoRA」两种加载方式实测，"你是谁"均回答
"我是 Qwen，由阿里云研发的超大规模语言模型"，未输出"铭言"。合并本身无误（分片哈希与底座不同、
模板正确、权重 dtype 正确），问题出在训练数据配比：
- 训练集 8721 条中，含"铭言"仅 40 条，「你是谁→铭言」同 variant 仅 8 条，占比 0.09%
- 通用指令 alpaca-gpt4-data-zh 占 7617 条（87%），把模型拉回通用分布
- 正确回答"铭言"的样本只有 1 种问法，泛化不足

### 修复方案（待执行，预估 40 分钟）
1. 身份语料扩充：你是谁 / 你叫什么 / 介绍下你自己 / 你是什么模型 / 谁研发的 / 你和通义千问什么关系 等
   12~20 种问法，每种 ×12，约 200+ 条
2. 补入准确自述：上下文窗口 262144 tokens（当前误答 32768）
3. 调整配比：alpaca 降采样至 4000 条左右，提升业务与身份语料权重
4. 重训 → 重新合并 → 双重加载方式复测（merged 与 底座+LoRA 均须通过）

## 其他已知问题
1. 偶发过口语化用词（如"一丢丢"），需清洗闲聊语料。

## 后续方向
单卡 4090 自研底座上限约 0.5B；4B 级可行路线为领域 CPT（4B + 1~3 亿 token 业务语料，1~2 天）。

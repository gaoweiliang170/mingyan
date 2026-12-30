# 铭言训练交接包 · 环境与操作说明

> 打包时间：2026-12-29　出品：吕梁铭文亚太科技
> **用途：临时迁移到外部算力机继续训练，训完回传原实例。**
> **注意：本包含 v5 权重，其训练集含 CC BY-NC 4.0 语料，仅限研究，禁止商用。**

## 一、目录结构

```
mingyan/
├── out_mingyan_v5/merged/      合并后完整模型（7.6G，bf16，2 分片）
├── adapters/v5-lora/           LoRA 适配器（253M，rank 32）
├── data/                       训练数据
│   ├── mingyan_train_v5.jsonl  主训练集 8721 条（含 NC 语料，勿商用）
│   ├── mingyan_sft_v3.jsonl    自建 98 条（干净，可商用）
│   ├── mingyan_sft.jsonl       自建 88 条（早期版）
│   └── daily_chat.jsonl        日常对话样本
├── docs/                       服务/部署/产品/训练文档 6 篇
├── train_v5.sh                 v5 训练脚本（路径需按新机器改）
├── build_v5.py                 数据配比构建脚本
├── infer_v5_test.py            两种加载方式的自检脚本
├── rag_server.py / build_index.py   RAG 检索问答（可选的推理侧）
├── VERSIONS.md                 版本台账（谱系/超参/废弃清单）
└── MODEL_CARD.md               模型卡（缺陷与许可说明）
```

## 二、环境（原实例实测版本）

| 组件 | 版本 |
|---|---|
| Python | 3.10+ |
| torch | 2.14.1+cu130 |
| transformers | 5.20.2 |
| modelscope | 1.40.3 |
| peft | 0.21.3 |
| accelerate | 1.15.0 |
| trl | 0.29.1 |
| ms-swift | 4.6.2 |

安装参考：

```bash
pip install torch==2.14.1 --index-url https://pypi.org/simple
pip install modelscope==1.40.3 transformers==5.20.2 peft==0.21.3 accelerate==1.15.0 trl==0.29.1
pip install ms-swift==4.6.2
```

> 注意 ms-swift 4.x 的参数是 `--tuner_type`，不是旧版的 `--train_type`。

## 三、开始训练前必须改的三处

1. `train_v5.sh` 里的 `--model` 指向底座绝对路径，新机器路径不同，必须改成新机器上 `Qwen3-4B-Instruct-2507` 的实际目录。
2. `--dataset` 路径同样要改。
3. `--output_dir` 改到新机器的数据盘（别写系统盘）。

底座：`Qwen3-4B-Instruct-2507`（原生上下文 262144，bf16 约 7.6G 显存占用＋训练开销，24G 卡够用）。

原实例实测基线：`bs=8 / ga=2 / max_length=2048` → 0.767 s/it，显存峰值 23.03 GiB。新卡显存更大可等比放大 bs。

## 四、训完回传原服务器

回传前先确认实例仍在运行（付费实例可能被回收，回了就白传）。

**从外部机器（Linux）**
```bash
scp -P <SSH端口> -r ./out_mingyan_v6 root@<服务器IP>:/root/mingyan/out_friend_v6/
```

**从 Windows PowerShell**
```powershell
scp -P <SSH端口> -r "F:\out_mingyan_v6" root@<服务器IP>:/root/mingyan/out_friend_v6/
```

密码：`<已移除>`

回传后到实例上核验：

```bash
du -sh /root/mingyan/out_friend_v6
ls /root/mingyan/out_friend_v6
md5sum /root/mingyan/out_friend_v6/*.safetensors
```
与本机算出的 md5 对比，一致才算传完整。

## 五、v6 的训练目标（交接背景）

v5 存在两个必须修的问题：

1. **身份失效**：问"你是谁"会答"我是 Qwen，由阿里云研发"。
   根因：通用语料占 87%，铭言身份样本仅 40 条（0.09%）。
2. **数据不合规**：主训练集含 `alpaca-gpt4-data-zh`，许可 CC BY-NC 4.0，禁止商用。

v6 的修法：

- 通用语料换 `AI-ModelScope/COIG-CQIA`（Apache-2.0）与 `AI-ModelScope/firefly-train-1.1M`（Apache-2.0），弃用 alpaca
- 身份改由 system 前缀承载，训练与推理逐字一致
- 身份样本扩到 200+ 条，覆盖 12–20 种问法，含否定样本（问"你是通义千问吗"要否认）
- 事实口径按服务端实际限制表述，不夸大上下文
- 五条验收：两种加载方式、12 问法盲测、否定测试、事实一致性、通用能力不退化

## 六、可商用红线

- `mingyan_train_v5.jsonl`：**不可商用**（含 NC 语料），仅作研究与对照
- `mingyan_sft_v3.jsonl`：自建，可商用
- v6 训练集必须全部来自 Apache-2.0 / MIT 等允许商用的源，构建脚本里保留来源与许可记录

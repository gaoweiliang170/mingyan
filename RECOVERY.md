# RECOVERY — 铭言 MingYan 全量数据手册

> 本文件用于服务器（i-2.gpushare.com）不可用时的**完整重建**。
> 归档时间：2026-12-30 18:35（UTC+8）
> 数据总量：**Release 30 个资产 / 17.23 GB** + **仓库 113 个文件**

## 一、仓库与 Release

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/gaoweiliang170/mingyan.git （私有） |
| Release | https://github.com/gaoweiliang170/mingyan/releases/tag/v1.0-models |
| Release id | 503640787 |
| 资产数 | 30 |
| 资产总字节 | 18,504,002,131（17.23 GB） |
| 仓库文件数 | 113 |
| 末次提交 | 8233450 |

## 二、三步重建

```bash
# 1. 拉代码与配置（含所有源码、数据、日志、分词器、索引）
git clone https://github.com/gaoweiliang170/mingyan.git
cd mingyan

# 2. 拉 Release 全部资产
curl -L -H "Authorization: token <TOKEN>" \
  https://api.github.com/repos/gaoweiliang170/mingyan/releases/503640787/assets?per_page=100 \
  | grep -o '"browser_download_url": *"[^"]*"' | cut -d'"' -f4 \
  | xargs -n1 curl -L -O -J

# 3. 按下方命令合并分卷
```

## 三、分卷合并对照表（务必逐条执行）

| 合并产物 | 合并命令 | 目标字节数 | 校验 |
|---|---|---|---|
| firefly-train-1.1M.jsonl | `cat firefly-part-*.bin > firefly-train-1.1M.jsonl` | 1,171,119,212 | ✅ |
| v5 merged model-00001-of-00002.safetensors | `cat v5merged-00001-part-*.bin > model-00001-of-00002.safetensors` | 4,990,818,672 | ✅ |
| v5 merged model-00002-of-00002.safetensors | `cat v5merged-00002-part-*.bin > model-00002-of-00002.safetensors` | 3,054,163,328 | ✅ |
| 底座 model-00001-of-00003.safetensors | `cat base-00001-part-*.bin > model-00001-of-00003.safetensors` | 3,957,900,840 | ✅ |
| 底座 model-00002-of-00003.safetensors | `cat base-00002-part-*.bin > model-00002-of-00003.safetensors` | 3,987,450,520 | ✅ |

无需合并（单文件直取）：

| 资产 | 字节数 |
|---|---|
| mingyan_train_v7.jsonl | 155,579,591 |
| v5-lora-adapter_model.safetensors | 264,308,896 |
| v8-lora-adapter_model.safetensors | 264,308,896 |
| base-00003-of-00003.safetensors | 99,630,640 |
| cache-v7_packed.npy | 156,426,368 |
| cache-v7_packed_1024.npy | 167,047,296 |
| cache-v7_packed_1536.npy | 160,911,488 |
| cache-v8_packed_1536.npy | 74,336,384 |

合并后校验字节数：
```bash
stat -c "%n %s" model-00001-of-00002.safetensors   # 4990818672
```
字节数一致即为完整，不一致说明下载残缺，需重下对应分卷。

## 四、目录归位

```bash
mkdir -p models/qwen3-4b out_mingyan_v5/merged adapters/v5-lora adapters/v8-lora
cp base-*.safetensors  models/qwen3-4b/          # 重命名为 model-0000X-of-00003.safetensors
cp model-0000*-of-00002.safetensors out_mingyan_v5/merged/
cp v5-lora-adapter_model.safetensors adapters/v5-lora/adapter_model.safetensors
cp v8-lora-adapter_model.safetensors adapters/v8-lora/adapter_model.safetensors
cp cache-*.npy cache/                            # 改名去掉 cache- 前缀
```
分词器、config、index 等已在仓库 `base_model/qwen3-4b/`、`model_configs/v5-merged/`、`model_configs/v8/`、`index/` 中。

## 五、模型版本现状

| 版本 | 形态 | 训练数据 | 说明 |
|---|---|---|---|
| v5 | 全参合并权重（2 分片 8.05 GB） | firefly 1.1M + 自有语料 | 已可用，配 `model_configs/v5-merged/` |
| v5-lora | LoRA r=32 | 同上 | 264 MB，附在底座上 |
| v7 | 全参训练（日志留档） | mingyan_train_v7 155 MB | 权重未单独保留，配置在 `model_configs/` |
| **v8** | **LoRA r=32 alpha=64 dropout=0.05** | **mingyan_train_v8 73.4 MB / 79,320 条** | **最新，2026-12-30 训练完成** |

### v8 训练实况
- 脚本：`src/train_v7.py`（v8 复用 v7 训练器）
- 参数：BS=5、GA=1、EPOCHS=1、MAXLEN=1536、LR=1.5e-4、GRAD_CKPT=1、CACHE_TAG=v8
- 步数：2419 步/epoch，实跑 2400+
- 耗时：**3.38 小时**，1528 tok/s，VRAM 24.4 G
- loss：收敛至 **2.93**（step 2400）
- 底座路径需改：`adapter_config.json` 中 `base_model_name_or_path` 原为服务器绝对路径 `/hy-tmp/mingyan/models/qwen3-4b`，重建后需改为本地实际路径
- 完整日志：`logs/train_v8.log`

## 六、数据与代码清单

- **源码**：train_v5.sh、train_v6.py、train_v7.py、build_v5/v6/v7.py、pick_v8.py、eval_v6/v7.py、infer_v5_test.py、rag_server.py、dl_4b.py、build_index.py、wait_v7/v8.sh → `src/`
- **训练数据**：mingyan_train_v8.jsonl（79,320 条）、mingyan_train_v7.jsonl、mingyan_sft.jsonl、mingyan_sft_v3.jsonl、daily_chat.jsonl、firefly-train-1.1M → `data/`
- **RAG 索引**：vec.npy（65 KB）、chunks.json（10 KB） → `index/`
- **历史归档**：v4 及更早的 29 个日志/脚本/状态文件 → `archive/legacy-20261229/`
- **全量日志**：训练、评测、部署、迁移、上传共 24 份 → `logs/`
- **文档**：MODEL_CARD.md、VERSIONS.md、ENV_README.md + docs/ 6 篇

## 七、上传时踩过的坑（重建时参考）

1. GitHub 单文件硬限 **100 MB**，单 Release 资产上限 **2 GB** → 大文件必须切分卷
2. 分卷 **≤900 MB**，超过会导致 `curl --data-binary` 报 out of memory（1992294400 字节分卷实测失败）
3. `git push` 与 `curl` 上传**会争抢带宽**，并发可能触发 `GnuTLS recv error (-110)` → 必须串行
4. git remote 若写成 `https://<token>@github.com/...`（token 当用户名、密码空），非交互环境会失败并报 `could not read Password` → 必须写成 `https://<user>:<token>@github.com/...`
5. 上传速度实测 1.6–12.7 MB/s，波动大，共 17.23 GB 全量上传约 40 分钟


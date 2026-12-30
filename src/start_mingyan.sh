#!/bin/bash
# 铭言 1.5B LoRA 正式训练：中文指令数据集 5000 条 × 2 epoch
export DATASET_ID='AI-ModelScope/alpaca-gpt4-data-zh#5000'
export OUT=/root/mingyan/out_mingyan
export EPOCHS=2
export BS=8
export GA=2
export MAXLEN=2048
export PACK=0
export MAX_RETRY=2
exec bash /root/mingyan/auto_train.sh

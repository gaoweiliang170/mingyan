#!/bin/bash
# 铭言 v2：自建可商用数据（88 条精选 Q-A）微调
export DATA=/root/mingyan/data/mingyan_sft.jsonl
export OUT=/root/mingyan/out_v2
export EPOCHS=6
export BS=4
export GA=2
export MAXLEN=1024
export PACK=0
export MAX_RETRY=2
exec bash /root/mingyan/auto_train.sh

#!/bin/bash
export DATA=/root/mingyan/data/mingyan_sft_v3.jsonl
export OUT=/root/mingyan/out_v3
export EPOCHS=12
export BS=4
export GA=2
export MAXLEN=1024
export RANK=32
export PACK=0
export MAX_RETRY=2
exec bash /root/mingyan/auto_train.sh

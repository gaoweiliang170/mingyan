#!/bin/bash
export DATASET_ID='AI-ModelScope/alpaca-gpt4-data-zh#500'
export OUT=/root/mingyan/out_resume
export EPOCHS=1
export BS=8
export GA=2
export MAXLEN=1024
export SAVE_STEPS=5
export PACK=0
export MAX_RETRY=3
exec bash /root/mingyan/auto_train.sh

#!/bin/bash
PID=$1
while [ -d /proc/$PID ]; do sleep 120; done
hostname > /hy-tmp/mingyan/v8_eval.log 2>&1
date >> /hy-tmp/mingyan/v8_eval.log
cd /hy-tmp/mingyan && LORA=/hy-tmp/mingyan/out_mingyan_v8 python3 -u eval_v7.py >> /hy-tmp/mingyan/v8_eval.log 2>&1

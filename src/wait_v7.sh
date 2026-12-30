#!/bin/bash
PID=$1
while [ -d /proc/$PID ]; do sleep 120; done
hostname > /hy-tmp/mingyan/v7_eval.log 2>&1
date >> /hy-tmp/mingyan/v7_eval.log
cd /hy-tmp/mingyan && python3 -u eval_v7.py >> /hy-tmp/mingyan/v7_eval.log 2>&1

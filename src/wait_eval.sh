#!/bin/bash
LOG=/hy-tmp/mingyan/v6_eval.log
PID=35412
echo "watcher start $(date)" > $LOG
while kill -0 $PID 2>/dev/null; do sleep 30; done
echo "训练进程结束 $(date)" >> $LOG
if [ -d /hy-tmp/mingyan/out_mingyan_v6 ]; then
  echo "adapter 已生成，开始推理测试" >> $LOG
  cd /hy-tmp/mingyan && python3 eval_v6.py >> $LOG 2>&1
else
  echo "训练未生成 adapter，跳过测试" >> $LOG
  tail -30 /hy-tmp/train_v6.log >> $LOG
fi
echo "ALL_DONE $(date)" >> $LOG

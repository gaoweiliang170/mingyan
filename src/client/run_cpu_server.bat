@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set HF_HOME=F:\env\hf
set TORCH_HOME=F:\env\torch
set TMP=F:\env\temp
set TEMP=F:\env\temp
set XDG_CACHE_HOME=F:\env\cache
set MINGYAN_DEVICE=cpu
set CUDA_VISIBLE_DEVICES=-1
set OMP_NUM_THREADS=16
cd /d F:\mingyan\app
echo [boot] MINGYAN_DEVICE=%MINGYAN_DEVICE% CUDA_VISIBLE=%CUDA_VISIBLE_DEVICES% > F:\mingyan\logs\app_cpu2.log
"F:\env\python311\python.exe" server.py --port 8773 >> F:\mingyan\logs\app_cpu2.log 2>&1
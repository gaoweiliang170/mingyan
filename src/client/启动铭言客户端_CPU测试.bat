@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set HF_HOME=F:\env\hf
set TORCH_HOME=F:\env\torch
set TMP=F:\env\temp
set TEMP=F:\env\temp
set XDG_CACHE_HOME=F:\env\cache
set MINGYAN_DEVICE=cpu
cd /d F:\mingyan\app

echo [铭言] 启动客户端（CPU 测试模式，GPU 训练期间使用）...
echo [铭言] 生成速度约 2 tok/s，一句话约 20-40 秒，属正常。
start "" /min cmd /c "timeout /t 45 >nul & start http://127.0.0.1:8771"
"F:\env\python311\python.exe" server.py --port 8771
echo.
echo [铭言] 服务已退出。
pause
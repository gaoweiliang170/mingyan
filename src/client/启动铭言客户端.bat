@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set HF_HOME=F:\env\hf
set TORCH_HOME=F:\env\torch
set TMP=F:\env\temp
set TEMP=F:\env\temp
set XDG_CACHE_HOME=F:\env\cache
cd /d F:\mingyan\app

echo [铭言] 启动客户端（真实模型）...
start "" /min cmd /c "timeout /t 12 >nul & start http://127.0.0.1:8770"
"F:\env\python311\python.exe" server.py --port 8770
echo.
echo [铭言] 服务已退出。
pause
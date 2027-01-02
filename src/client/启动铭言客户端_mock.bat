@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set TMP=F:\env\temp
set TEMP=F:\env\temp
cd /d F:\mingyan\app

echo [铭言] 启动客户端（mock 联调模式，不加载模型）...
start "" /min cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8770"
"F:\env\python311\python.exe" server.py --mock --port 8770
echo.
echo [铭言] 服务已退出。
pause
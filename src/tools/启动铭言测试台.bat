@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set HF_HOME=F:\env\hf
set TORCH_HOME=F:\env\torch
set TMP=F:\env\temp
set TEMP=F:\env\temp
"F:\env\python311\python.exe" "F:\mingyan\tools\mingyan_test.py" %*
echo.
pause
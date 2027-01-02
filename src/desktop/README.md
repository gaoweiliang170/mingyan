# 铭言 MingYan 桌面版

本地运行的大模型桌面客户端，双击即用，无需浏览器、无需联网即可对话（联网搜索工具除外）。

## 启动

双击 `F:\mingyan\desktop\dist\MingYan.exe`。

启动后：

1. 自动检测显卡空闲显存。
   - 显存充足（≥ 9 GB）：使用 GPU 推理。
   - 显存不足（训练占满）：自动切到 CPU 推理，不会抢占训练卡。
2. 自动拉起后端并加载模型（CPU 约 20–40 秒，GPU 更快）。
3. 打开深色原生窗口，标题「铭言 MingYan」。

关闭窗口即结束后端进程，不会留下后台残留。

## 模型档位

| 档位 | 目录 | 说明 |
| --- | --- | --- |
| PRO | `F:\mingyan\models\MingYan-4B-v4pro` | 六代融合 r=64，504 MB，效果最好 |
| FLASH | `F:\mingyan\models\MingYan-4B-v4flash` | 后四代 r=32，252 MB |
| AIR | `F:\mingyan\models\MingYan-4B-v4air` | 两代轻量 r=16，126 MB，最快 |
| V12 | `F:\mingyan\models\MingYan-4B-v12` | 单代适配器 |

左侧点档位卡片可热切换，不用重载基座。

## 界面功能

- 左侧栏：模型档位、生成参数（工具调用开关、深度思考、温度、最大长度）。
- 主区域：欢迎页快捷提问、对话气泡、流式输出、Markdown 渲染。
- 工具调用：读取文件、列目录、联网搜索、截图类工具直接执行；写文件、执行命令、鼠标键盘类工具会弹确认框。
- 右上角：新建对话、清空当前对话。
- 快捷键：`Enter` 发送，`Shift+Enter` 换行，生成中可点停止。

## 命令行用法

```bat
:: 启动并自动提一个问题（便于演示与自检）
MingYan.exe --q "你是谁"
```

## 日志

- 启动日志：`F:\mingyan\logs\desktop.log`
- 后端目录：`F:\mingyan\app`（`server.py`、`engine.py`、`tools.py`、`static\index.html`）

可用环境变量覆盖：

| 变量 | 作用 |
| --- | --- |
| `MINGYAN_APP` | 后端目录 |
| `MINGYAN_PYTHON` | 后端 Python 解释器路径 |
| `MINGYAN_DEVICE` | `cuda` 或 `cpu`，强制推理设备 |

## 重新打包

```bat
cd F:\mingyan\desktop
"F:\env\python311\python.exe" -m PyInstaller --noconfirm --onefile --windowed ^
  --name MingYan --icon F:\mingyan\desktop\assets\mingyan.ico ^
  --collect-all webview main.py
```

产物：`F:\mingyan\desktop\dist\MingYan.exe`（约 17 MB，不含模型；模型始终从 F 盘加载）。

依赖：`pywebview`、`PyInstaller`，系统需 WebView2 Runtime（本机已装）。

## 常见问题

**窗口白屏**：确认 `F:\mingyan\app\static\index.html` 存在；查看 `desktop.log` 是否后端就绪。

**报 “No CUDA GPUs are available”**：后端已按显存自动走 CPU，若手动设置 `MINGYAN_DEVICE=cuda` 请确认训练已结束。

**回答很慢**：训练占用双卡时走 CPU float32，约 1.5–2.5 字/秒属正常；训练结束后重启本软件即可走 GPU。

**端口被占**：程序每次自动选空闲端口，无需手动配置。
# 铭言专用客户端

面向铭言（MingYan）模型的本地桌面客户端：流式对话、思考过程分离、工具调用、风险确认、版本切换。

## 目录

```
F:\mingyan\app\
├─ engine.py            推理引擎（base + 多 LoRA 适配器，流式生成，mock 支持）
├─ server.py            FastAPI 服务端（SSE 流式 + 工具循环 + 确认闸门）
├─ tools.py             工具执行器（8 个工具，风险分级，命令白名单）
├─ static\index.html    前端界面
├─ shots\               截屏输出目录
├─ 启动铭言客户端.bat        真实模型模式
└─ 启动铭言客户端_mock.bat   离线联调模式
```

## 启动

```
# 真实模型（需 GPU 空闲）
F:\env\python311\python.exe F:\mingyan\app\server.py --port 8770

# 或双击 启动铭言客户端.bat，浏览器自动打开 http://127.0.0.1:8770

# 离线联调（不加载模型，验证界面与工具链路）
F:\env\python311\python.exe F:\mingyan\app\server.py --mock --port 8770
```

## 架构

```
用户输入
  └─> SSE /api/chat
        └─> engine.generate_stream()  流式 token
              ├─ 正文        -> delta 事件（前端气泡）
              ├─ <think>     -> think 事件（前端折叠块）
              └─ <tool>{...} -> tool_call 事件
                    └─ 风险闸门
                          ├─ safe    -> 直接执行
                          └─ confirm -> confirm 事件 -> 前端弹窗
                                          ├─ 允许 -> /api/confirm(allow=true)
                                          └─ 拒绝 -> 回填拒绝原因
                    └─ tools.execute() -> tool_result 事件
                          └─ 回填 <tool_result> 给模型，进入下一轮（最多 4 轮）
```

关键设计：
- **正文与标签分离**：状态机解析 `<think>` / `<tool>`，正文只推用户可见内容，不把标签漏给界面。
- **风险闸门**：`write_file / run_shell / mouse_click / keyboard_type` 标记 `confirm`，必须经前端确认才执行；`read_file / list_dir / web_search / screenshot` 为 `safe` 直接执行。支持"本会话内不再询问"。
- **联网不靠记忆**：模型需要外部信息时输出 `web_search` 调用，由执行器真实请求（cn.bing → so.com → baidu 三级兜底），结果以 `<tool_result>` 回填，避免模型凭记忆编造。
- **深度思考**：模型输出 `<think>...</think>` 时前端单独折叠展示，不污染正文。

## 工具清单

| 工具 | 风险 | 说明 |
|---|---|---|
| read_file | safe | 读取本地文本文件，上限 512 KB |
| list_dir | safe | 列出目录内容 |
| web_search | safe | 联网搜索，多源兜底 |
| screenshot | safe | 全屏截图，存 `shots\` |
| write_file | confirm | 写入/覆盖本地文件 |
| run_shell | confirm | 白名单只读命令，拦截 format / rm -rf / rd /s 等 |
| mouse_click | confirm | 移动鼠标并左键单击 |
| keyboard_type | confirm | 剪贴板粘贴方式输入文本 |

## 已验证（2027-01-01，mock 模式 + 训练并行）

- `/api/status` 正常，适配器列表识别 v12 / v11 / v10。
- 前端页面 200，11.7 KB。
- 对话链路：`tool_call(web_search)` → 真实搜索结果 6 条（bing）→ `tool_result` → 第二轮总结，耗时 1.8s。
- 确认链路：`tool_call(write_file)` → `confirm` 弹窗事件 → `/api/confirm` 允许 → 文件真实落盘 5 字节 → `tool_result` 回传成功。
- `web_search` 改写后验证通过，返回含 2026-11/12 的最新条目，可用于反幻觉。

## 待接入

- 真实模型加载（等 v13 训练结束、双卡空闲后切换）。
- v13 适配器出现后自动出现在版本下拉框。
- 多工具连续调用（当前单轮单工具，最多 4 轮）。
- 训练状态面板（读取 `F:\mingyan\logs\train_v13.log` 展示 step/loss/eta）。
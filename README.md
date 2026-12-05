# Smooth Code

Smooth Code 是一个使用 DeepSeek API 的终端客户端，支持单次对话、流式输出和可调用计算器的 Agent Loop。

## 安装与运行

在项目根目录运行以下 PowerShell 命令。uv 会根据 `.python-version` 选择 Python 3.12。

```powershell
uv sync --locked
uv run smooth-code --help
Copy-Item auth.example.json auth.json
```

在本地 `auth.json` 中填入 DeepSeek API Key，示例模型为 `deepseek-flash`。`auth.json` 已由 Git 忽略。API Key 只用于 HTTPS 认证。`config.toml` 可以设置超时、重试、日志等级、上下文窗口和最大输出 Token。省略输出上限会使用服务端默认值，上下文窗口配置用于校验输出上限。

```powershell
uv run smooth-code chat "用一句话介绍 Python。"
uv run smooth-code chat --no-stream --system "用简体中文回答。" "什么是 HTTP？"
```

流式模式边接收边输出普通文本。日志和错误写入标准错误，便于将标准输出重定向到文件。

## Agent Loop

```powershell
uv run smooth-code agent "请用计算器计算 17 × 23。"
uv run smooth-code agent --no-stream "计算 17 × 23。"
```

`agent` 在一轮任务内保留对话上下文。模型决定是否使用计算器，Agent 按顺序执行同一批工具调用，并把结果交给模型继续回答。计算器支持加、减、乘、除，使用双精度浮点数。默认逐步流式显示模型正文，`--no-stream` 只显示最终回答。

`config.toml` 的 `[agent]` 默认为 8 次逻辑模型请求、180 秒整轮期限。期限覆盖模型请求、API 重试等待及工具处理。按 Ctrl+C 可中断任务，退出码为 130。

## 可选镜像

如果默认 PyPI 下载较慢，可以临时设置 `UV_DEFAULT_INDEX`。uv 会根据镜像重新解析并更新本地锁文件。共享的 `uv.lock` 使用默认 PyPI，提交前请恢复默认源并重新锁定。

```powershell
$env:UV_DEFAULT_INDEX = 'https://pypi.tuna.tsinghua.edu.cn/simple'
uv sync
Remove-Item Env:UV_DEFAULT_INDEX
```

本地锁文件已更新且依赖已安装时，可用 `uv run --no-sync smooth-code --help` 直接使用当前环境。

## Python 接口

`smooth_code.llm.base` 定义请求、响应、四种消息、工具 Schema 和工具调用。调用方可通过 `DeepSeekClient.complete(request)` 获取完整响应，或遍历 `DeepSeekClient.stream(request)` 获取 `ContentDelta` 和最后的 `CompletionResponse`。提前结束遍历时请关闭迭代器，例如用 `contextlib.closing`。

使用 `tool_call.function.parse_arguments()` 将参数解析成 JSON 对象。后续请求可以保留返回的 `AssistantMessage`，并用带相同 `tool_call_id` 的 `ToolMessage` 回传结果。

使用 `AsyncDeepSeekClient` 配合 `AgentLoop.run_turn(prompt, state=TurnState())` 运行 Agent。`TurnState` 记录消息、模型步数和结束状态。流式回调 `on_text(step, text)` 接收正文片段和当前模型步数。需要继续已有上下文时，可以用完整的消息历史初始化一个新的 `TurnState`。

## 测试

```powershell
uv run pytest
```

默认测试用模拟传输验证协议和失败路径。配置本地密钥后，可显式运行以下真实 API 冒烟测试。测试会发送实际请求并可能消耗额度。

```powershell
uv run pytest --live-deepseek tests/test_live_deepseek.py
```

只验证 Agent 计算器闭环时，在同一命令末尾添加 `-k agent_calculator`。

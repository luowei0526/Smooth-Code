# Smooth Code

Smooth Code 是一个使用 DeepSeek API 的终端客户端。当前支持单轮对话、流式输出和供 Python 调用方使用的工具调用协议。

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

使用 `tool_call.function.parse_arguments()` 将参数解析成 JSON 对象。后续请求可以保留返回的 `AssistantMessage`，并用带相同 `tool_call_id` 的 `ToolMessage` 回传结果。工具调度与执行将在后续阶段实现。

## 测试

```powershell
uv run pytest
```

默认测试用模拟传输验证协议和失败路径。配置本地密钥后，可显式运行以下真实 API 冒烟测试。测试会发送实际请求并可能消耗额度。

```powershell
uv run pytest --live-deepseek tests/test_live_deepseek.py
```

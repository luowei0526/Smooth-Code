import asyncio
from contextlib import closing
from pathlib import Path
from typing import Annotated

import click
import typer
from rich.console import Console
from rich.text import Text

from smooth_code.config import load_auth, load_settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState
from smooth_code.llm.base import CompletionRequest, ContentDelta, Message, SystemMessage, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient, DeepSeekClient
from smooth_code.security.confirmation import TerminalConfirmation, terminal_text
from smooth_code.security.models import PermissionMode
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.utils.exceptions import SmoothCodeError
from smooth_code.utils.logger import configure_logging

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, add_completion=False)


@app.callback()
def root() -> None:
    """Smooth Code 终端客户端。"""


@app.command()
def chat(
    prompt: Annotated[str, typer.Argument(help="发送给 DeepSeek 的消息。")],
    stream: Annotated[bool, typer.Option("--stream/--no-stream", help="逐段输出模型回答。")] = True,
    system: Annotated[str | None, typer.Option(help="可选的系统消息。")] = None,
) -> None:
    """向 DeepSeek 发送单轮对话。"""
    stdout = Console()
    stderr = Console(stderr=True)
    printed = False
    try:
        project_root = Path.cwd()
        settings = load_settings(project_root)
        configure_logging(settings.logging.level)
        auth = load_auth(project_root)
        messages: list[Message] = []
        if system is not None:
            messages.append(SystemMessage(content=system))
        messages.append(UserMessage(content=prompt))
        request = CompletionRequest(messages=messages)

        with DeepSeekClient(auth, settings.llm) as client:
            if stream:
                with closing(client.stream(request)) as events:
                    for event in events:
                        if isinstance(event, ContentDelta) and event.content:
                            stdout.print(Text(event.content), end="", soft_wrap=True)
                            printed = True
                if printed:
                    stdout.print()
            else:
                content = client.complete(request).message.content
                if content:
                    stdout.print(Text(content), soft_wrap=True)
    except KeyboardInterrupt:
        if printed:
            stdout.print()
        stderr.print("已中断。")
        raise typer.Exit(130) from None
    except SmoothCodeError as error:
        if printed:
            stdout.print()
        stderr.print(Text(str(error)))
        raise typer.Exit(1) from None


@app.command()
def agent(
    prompt: Annotated[str, typer.Argument(help="交给 Agent 的任务。")],
    stream: Annotated[bool, typer.Option("--stream/--no-stream", help="逐段输出模型正文。")] = True,
    system: Annotated[str | None, typer.Option(help="可选的系统消息。")] = None,
    workspace: Annotated[Path | None, typer.Option(help="工具工作区，默认为当前目录。")] = None,
    permission_mode: Annotated[PermissionMode | None, typer.Option(help="覆盖配置文件中的权限模式。")] = None,
) -> None:
    """运行一轮可使用工作区工具的 Agent 任务。"""
    stdout = Console()
    stderr = Console(stderr=True)
    last_step = 0
    line_open = False

    def emit(step: int, text: str) -> None:
        nonlocal last_step, line_open
        if last_step != step and line_open:
            stdout.print()
        stdout.print(Text(terminal_text(text, multiline=True)), end="", soft_wrap=True)
        last_step = step
        line_open = not text.endswith("\n")

    try:
        project_root = Path.cwd()
        settings = load_settings(project_root)
        configure_logging(settings.logging.level)
        auth = load_auth(project_root)
        state = TurnState(messages=[SystemMessage(content=system)] if system is not None else [])
        registry = create_tool_registry(
            workspace or project_root,
            permission_mode=permission_mode if permission_mode is not None else settings.permissions.mode,
            confirm=TerminalConfirmation(stderr, secret=auth.api_key.get_secret_value()),
        )

        async def run() -> None:
            async with AsyncDeepSeekClient(auth, settings.llm) as client:
                loop = AgentLoop(client, settings.agent, registry)
                final = await loop.run_turn(prompt, state=state, stream=stream, on_text=emit)
                if not stream and final.message.content:
                    emit(state.steps, final.message.content)

        asyncio.run(run())
    except KeyboardInterrupt:
        stderr.print("已中断。")
        raise typer.Exit(130) from None
    except SmoothCodeError as error:
        stderr.print(Text(str(error)))
        raise typer.Exit(1) from None
    finally:
        if line_open:
            stdout.print()


def main() -> None:
    try:
        raise SystemExit(app(standalone_mode=False))
    except (click.Abort, KeyboardInterrupt):
        raise SystemExit(130) from None
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from None

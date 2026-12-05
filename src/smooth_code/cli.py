import asyncio
from contextlib import AsyncExitStack, ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import click
import typer
from rich.console import Console
from rich.text import Text

from smooth_code.config import load_auth, load_settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import CompletionRequest, ContentDelta, Message, SystemMessage, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient, DeepSeekClient
from smooth_code.llm.tokens import TokenCounter
from smooth_code.mcp.manager import MCPManager
from smooth_code.mcp.secrets import configured_secrets
from smooth_code.memory.manager import MemoryManager
from smooth_code.memory.store import Scope
from smooth_code.security.confirmation import TerminalConfirmation, terminal_text
from smooth_code.security.models import PermissionMode
from smooth_code.sessions.manager import SessionManager
from smooth_code.teams.cli import team_commands
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.output_manager import ToolOutputManager
from smooth_code.utils.exceptions import MemoryStoreError, SessionError, SmoothCodeError
from smooth_code.utils.logger import configure_logging

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, add_completion=False)
sessions = typer.Typer(no_args_is_help=True, help="管理当前工作区的会话。")
memory_commands = typer.Typer(no_args_is_help=True, help="查看和清理长期记忆。")
app.add_typer(sessions, name="session")
app.add_typer(memory_commands, name="memory")
app.add_typer(team_commands, name="team")

WorkspaceOption = Annotated[Path | None, typer.Option(help="工具工作区，默认为当前目录。")]
ModeOption = Annotated[PermissionMode | None, typer.Option(help="覆盖权限模式。")]
StreamOption = Annotated[bool, typer.Option("--stream/--no-stream", help="逐段输出模型正文。")]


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

        counter = TokenCounter(project_root / "deepseek_v4_tokenizer" / "tokenizer.json")
        with DeepSeekClient(auth, settings.llm, counter=counter) as client:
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
    workspace: WorkspaceOption = None,
    permission_mode: ModeOption = None,
    session_id: Annotated[str | None, typer.Option("--session", help="在指定会话中开始新一轮。")] = None,
    no_session: Annotated[bool, typer.Option("--no-session", help="临时运行，不持久化会话。")] = False,
    no_mcp: Annotated[bool, typer.Option("--no-mcp", help="本次运行不连接 MCP 服务。")] = False,
) -> None:
    """运行一轮可使用工作区工具的 Agent 任务。"""
    if session_id is not None and no_session:
        raise typer.BadParameter("--session 和 --no-session 不能同时使用。")
    _agent(prompt, stream, system, workspace, permission_mode, session_id, no_session=no_session, no_mcp=no_mcp)


@sessions.command("resume")
def resume_session(
    identifier: str,
    workspace: WorkspaceOption = None,
    stream: StreamOption = True,
    permission_mode: ModeOption = None,
    retry_tool: Annotated[str | None, typer.Option(help="核查后重试结果未知的调用 ID。")] = None,
    skip_tool: Annotated[str | None, typer.Option(help="将指定调用标记为结果未知并继续。")] = None,
    no_mcp: Annotated[bool, typer.Option("--no-mcp", help="本次运行不连接 MCP 服务。")] = False,
) -> None:
    """恢复指定会话的未完成任务。"""
    if retry_tool is not None and skip_tool is not None:
        raise typer.BadParameter("--retry-tool 和 --skip-tool 不能同时使用。")
    _agent(None, stream, None, workspace, permission_mode, identifier, retry_tool=retry_tool, skip_tool=skip_tool, no_mcp=no_mcp)


def _agent(
    prompt: str | None, stream: bool, system: str | None, workspace: Path | None,
    permission_mode: PermissionMode | None, session_id: str | None, *, no_session: bool = False,
    retry_tool: str | None = None, skip_tool: str | None = None, no_mcp: bool = False,
) -> None:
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

    def finish_line() -> None:
        nonlocal line_open
        if line_open:
            stdout.print()
            line_open = False

    state = TurnState()
    try:
        project_root = Path.cwd()
        settings = load_settings(project_root)
        configure_logging(settings.logging.level)
        auth = load_auth(project_root)
        counter = TokenCounter(project_root / "deepseek_v4_tokenizer" / "tokenizer.json")
        secret = auth.api_key.get_secret_value()
        mcp_secrets = configured_secrets()
        workspace = workspace or project_root
        system_message = SystemMessage(content=system) if system is not None else None
        if no_session:
            store = nullcontext(None)
        else:
            manager = SessionManager(workspace)
            session_id = session_id if session_id is not None else manager.create()
            store = manager.open(session_id, secret=secret, secrets=mcp_secrets, writable=True)

        with store as journal, ExitStack() as lifetime:
            mode = permission_mode
            if mode is None and prompt is None and journal is not None:
                mode = journal.permission_mode
            if mode is None:
                mode = settings.permissions.mode
            if system_message is not None and journal is None:
                state.messages.append(system_message)
            memory = (MemoryManager(workspace, secrets=(secret, *mcp_secrets))
                      if settings.memory.enabled and journal is not None else None)
            output_directory = (journal.output_directory if journal else
                                Path(lifetime.enter_context(TemporaryDirectory(prefix="smooth-code-outputs-"))))
            registry = create_tool_registry(
                workspace, permission_mode=mode, confirm=TerminalConfirmation(stderr, secret=secret),
                output_directory=output_directory, session_output=journal is not None,
            )
            if journal is not None:
                stderr.print(Text(f"会话 {journal.id}"))

            async def run() -> None:
                def options(record=None) -> dict:
                    kwargs = {"counter": counter, "protected_secrets": mcp_secrets}
                    if record is not None:
                        kwargs["record_attempt"] = lambda body, attempt: record(body, attempt, counter.count(body))
                    return kwargs

                async with AsyncExitStack() as stack:
                    mcp = None
                    if settings.mcp.enabled and not no_mcp:
                        mcp = await stack.enter_async_context(MCPManager(
                            workspace, registry, settings.mcp, loaded=journal.load_mcp_tools() if journal else None,
                            persist=journal.save_mcp_tools if journal else None, secrets=(secret, *mcp_secrets),
                            report=lambda server, error: stderr.print(Text(terminal_text(f"MCP {server}：{error}"))),
                        ))
                    client = await stack.enter_async_context(AsyncDeepSeekClient(
                        auth, settings.llm, **options(journal.request_attempt if journal else None),
                    ))
                    auxiliary_settings = settings.llm.model_copy(update={"max_retries": 0})

                    def auxiliary_completion(purpose, record):
                        auxiliary_client = None

                        async def complete(request: CompletionRequest):
                            nonlocal auxiliary_client
                            if auxiliary_client is None:
                                auxiliary_client = await stack.enter_async_context(AsyncDeepSeekClient(
                                    auth, auxiliary_settings, purpose=purpose, **options(record),
                                ))
                            return await auxiliary_client.complete(request)

                        return complete

                    outputs = ToolOutputManager(
                        output_directory, cache_directory=journal.directory if journal else None,
                        summarize=auxiliary_completion("tool_output_summary", journal.summary_attempt if journal else None),
                        secrets=(secret, *mcp_secrets), context_window=client.context_window,
                        max_output_tokens=settings.llm.max_output_tokens,
                    )
                    loop = AgentLoop(
                        client, settings.agent, registry, mcp=mcp, output_manager=outputs,
                        context_settings=settings.context, memory=memory,
                        summarize_context=auxiliary_completion(
                            "context_summary", journal.context_summary_attempt if journal else None,
                        ),
                    )
                    final = await loop.run_turn(
                        prompt, state=state, stream=stream, on_text=emit, journal=journal, system=system_message,
                        permission_mode=mode, retry_tool=retry_tool, skip_tool=skip_tool,
                    )
                    if not stream and final.message.content:
                        emit(state.steps, final.message.content)
                    finish_line()
                    if (memory is not None and journal is not None and settings.memory.update_enabled
                            and mode is not PermissionMode.PLAN):
                        output_limit = min(1024, settings.llm.max_output_tokens or 1024)
                        if client.context_window is not None:
                            output_limit = min(output_limit, max(1, client.context_window // 8))
                        await memory.update(
                            journal, complete=auxiliary_completion("memory_update", journal.memory_update_attempt),
                            measure=lambda request, stream: client.measure(request, stream=stream),
                            max_output_tokens=output_limit,
                        )

            asyncio.run(run())
    except KeyboardInterrupt:
        if state.status is TurnStatus.SUCCEEDED:
            return
        stderr.print("已中断。")
        raise typer.Exit(130) from None
    except SmoothCodeError as error:
        stderr.print(Text(terminal_text(str(error), multiline=True)))
        raise typer.Exit(1) from None
    finally:
        finish_line()


MemoryScopeOption = Annotated[Scope, typer.Option("--scope", help="记忆范围。可选 user 或 project。")]


@memory_commands.command("show")
def show_memory(scope: MemoryScopeOption, workspace: WorkspaceOption = None) -> None:
    """查看指定范围的长期记忆。"""
    with _cli_errors():
        memory = MemoryManager(workspace or Path.cwd(), secrets=configured_secrets())
        for entry in memory.show(scope):
            source = f"{entry.source.session_id}/{entry.source.message_id}"
            typer.echo(terminal_text(f"{entry.id}\t{entry.category}\t{entry.text}\t{source}", multiline=True))


@memory_commands.command("clear")
def clear_memory(
    scope: MemoryScopeOption, workspace: WorkspaceOption = None,
    identifier: Annotated[str | None, typer.Option("--id", help="仅删除指定记忆。")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="确认清理。")] = False,
) -> None:
    """清理指定范围的长期记忆。"""
    with _cli_errors():
        memory = MemoryManager(workspace or Path.cwd())
        target = f"{scope.value} 记忆 {identifier}" if identifier else f"全部 {scope.value} 记忆"
        if not yes and not typer.confirm(f"删除{target}？", default=False, err=True):
            return
        if not memory.clear(scope, identifier):
            raise MemoryStoreError("指定记忆不存在。")


@sessions.command("new")
def new_session(workspace: WorkspaceOption = None) -> None:
    """创建一个空会话并输出 ID。"""
    with _cli_errors():
        typer.echo(SessionManager(workspace or Path.cwd()).create())


@sessions.command("list")
def list_sessions(workspace: WorkspaceOption = None) -> None:
    """列出工作区内的会话。"""
    with _cli_errors():
        for entry in SessionManager(workspace or Path.cwd()).list():
            typer.echo(f'{entry["id"]}\t{entry["status"]}\t{entry["created_at"]}')


@sessions.command("show")
def show_session(identifier: str, workspace: WorkspaceOption = None) -> None:
    """显示会话的原始消息记录。"""
    with _cli_errors(), SessionManager(workspace or Path.cwd()).open(identifier) as journal:
        for row in journal.records:
            typer.echo(terminal_text(row.model_dump_json(exclude_none=True)))


@sessions.command("export")
def export_session(
    identifier: str, output: Annotated[Path, typer.Option(help="UTF-8 JSONL 导出文件。")], workspace: WorkspaceOption = None,
) -> None:
    """将会话历史导出到新文件。"""
    with _cli_errors():
        SessionManager(workspace or Path.cwd()).export(identifier, output)


@sessions.command("delete")
def delete_session(
    identifier: str, workspace: WorkspaceOption = None,
    yes: Annotated[bool, typer.Option("--yes", help="确认永久删除指定会话。")] = False,
) -> None:
    """删除指定会话及其请求与工具输出。"""
    with _cli_errors():
        manager = SessionManager(workspace or Path.cwd())
        if not yes:
            with manager.open(identifier):
                pass
            if not typer.confirm(f"永久删除会话 {identifier}？", default=False, err=True):
                raise SessionError("已取消删除。")
        manager.delete(identifier)


@contextmanager
def _cli_errors():
    try:
        yield
    except SmoothCodeError as error:
        typer.echo(terminal_text(str(error), multiline=True), err=True)
        raise typer.Exit(1) from None


def main() -> None:
    try:
        raise SystemExit(app(standalone_mode=False))
    except (click.Abort, KeyboardInterrupt):
        raise SystemExit(130) from None
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from None

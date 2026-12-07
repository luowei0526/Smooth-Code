import asyncio
import json
import shlex
import sys
from contextlib import AsyncExitStack, ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import click
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.document import Document
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.lexers import SimpleLexer
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from smooth_code.config import GITHUB_TOKEN_ENV, load_agent_instructions, load_auth, load_settings, save_github_token
from smooth_code.core.context import RECENT_TURNS, ContextManager
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import CompletionRequest, ContentDelta, Message, SystemMessage, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient, DeepSeekClient
from smooth_code.llm.tokens import TokenCounter
from smooth_code.mcp.manager import MCPManager
from smooth_code.mcp.secrets import configured_secrets, credential
from smooth_code.memory.manager import MemoryManager
from smooth_code.memory.store import Scope
from smooth_code.security.confirmation import TerminalConfirmation, terminal_text
from smooth_code.security.models import PermissionMode
from smooth_code.security.permission_manager import SessionGrants
from smooth_code.sessions.manager import SessionManager
from smooth_code.skills import SkillCatalog
from smooth_code.teams.cli import team_commands
from smooth_code.teams.interactive import InteractiveTeams
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.output_manager import ToolOutputManager
from smooth_code.utils.exceptions import MemoryStoreError, SessionError, SmoothCodeError
from smooth_code.utils.logger import configure_logging
from smooth_code.utils.metrics import Metric, observe_metrics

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
    asyncio.run(_agent(prompt, stream, system, workspace, permission_mode, session_id,
                       no_session=no_session, no_mcp=no_mcp))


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
    asyncio.run(_agent(None, stream, None, workspace, permission_mode, identifier,
                       retry_tool=retry_tool, skip_tool=skip_tool, no_mcp=no_mcp))


def _session_manager(workspace: Path | None, project: Path) -> SessionManager:
    return SessionManager(workspace or project, storage_project=project)


async def _agent(
    prompt: str | None, stream: bool, system: str | None, workspace: Path | None,
    permission_mode: PermissionMode | None, session_id: str | None, *, no_session: bool = False,
    retry_tool: str | None = None, skip_tool: str | None = None, no_mcp: bool = False, interactive: bool = False,
    teams: InteractiveTeams | None = None, team_event: str | None = None,
    session_grants: SessionGrants | None = None,
) -> None:
    stdout = Console()
    stderr = Console(stderr=True)
    last_step = 0
    last_console = stdout
    line_open = False
    markdown_chunks: list[str] = []
    live: Live | None = None

    def render_markdown() -> Markdown:
        return Markdown("".join(markdown_chunks), hyperlinks=False)

    def begin_output(step: int, console: Console) -> None:
        nonlocal last_step, last_console
        if last_step != step or last_console is not console:
            finish_line()
        last_step = step
        last_console = console

    def emit(step: int, text: str) -> None:
        nonlocal line_open, live
        begin_output(step, stdout)
        safe_text = terminal_text(text, multiline=True)
        if stdout.is_terminal and stdout.is_interactive:
            markdown_chunks.append(safe_text)
            if not stream:
                return
            if live is None:
                live = Live(console=stdout, get_renderable=render_markdown,
                            redirect_stdout=False, redirect_stderr=False)
                live.start(refresh=True)
            return
        stdout.print(Text(safe_text), end="", soft_wrap=True)
        line_open = not text.endswith("\n")

    def emit_reasoning(step: int, text: str) -> None:
        nonlocal line_open
        begin_output(step, stderr)
        safe_text = terminal_text(text, multiline=True)
        stderr.print(Text(safe_text, style="orange1"), end="", soft_wrap=True)
        line_open = not text.endswith("\n")

    def finish_line() -> None:
        nonlocal line_open, live
        if live is not None:
            live.stop()
            live = None
        elif markdown_chunks:
            stdout.print(render_markdown())
        markdown_chunks.clear()
        if line_open:
            last_console.print()
            line_open = False

    def display(metric: Metric) -> None:
        if metric.category != "tool":
            return
        finish_line()
        label = {"started": "开始", "succeeded": "完成", "failed": "失败", "cancelled": "取消",
                 "blocked": "阻止"}[metric.outcome]
        style = {"started": "green", "succeeded": "green", "failed": "red"}.get(metric.outcome, "")
        elapsed = f" · {metric.elapsed_ms} ms" if metric.elapsed_ms is not None else ""
        stderr.print(Text(f"工具 {metric.label} · {label}{elapsed}", style=style))

    state = TurnState()
    try:
        project_root = Path.cwd()
        agent_instructions = load_agent_instructions(project_root)
        settings = load_settings(project_root)
        configure_logging(settings.logging.level)
        auth = load_auth(project_root)
        counter = TokenCounter(project_root / "deepseek_v4_tokenizer" / "tokenizer.json")
        secret = auth.api_key.get_secret_value()
        mcp_secrets = configured_secrets(auth)
        workspace = workspace or project_root
        system_message = SystemMessage(content=system) if system is not None else None
        if no_session:
            store = nullcontext(None)
        else:
            manager = _session_manager(workspace, project_root)
            session_id = session_id if session_id is not None else manager.create()
            store = manager.open(session_id, secret=secret, secrets=mcp_secrets, writable=True)

        with store as journal, ExitStack() as lifetime:
            if interactive and prompt is not None and journal is not None and journal.incomplete:
                raise SessionError(f"上一轮尚未完成。请在当前终端输入\n/resume {journal.id}")
            mode = permission_mode
            if mode is None and prompt is None and journal is not None:
                mode = journal.permission_mode
            if mode is None:
                mode = settings.permissions.mode
            automated = team_event is not None or (prompt is None and journal is not None and any(
                row.turn == journal.turn and row.team_event is not None for row in journal.records
            ))
            if automated:
                mode = PermissionMode.PLAN
            if system_message is not None and journal is None:
                state.messages.append(system_message)
            memory = (MemoryManager(workspace, storage_project=project_root, secrets=(secret, *mcp_secrets))
                      if settings.memory.enabled and journal is not None else None)
            output_directory = (journal.output_directory if journal else
                                Path(lifetime.enter_context(TemporaryDirectory(prefix="smooth-code-outputs-"))))
            registry = create_tool_registry(
                workspace, permission_mode=mode, confirm=TerminalConfirmation(stderr, secret=secret),
                output_directory=output_directory, session_output=journal is not None,
                command_denylist=settings.permissions.command_denylist,
                secrets=(secret, *mcp_secrets), allow_external_paths=not automated,
                session_grants=session_grants if not automated else None,
            )
            skills = SkillCatalog()
            for tool in skills.tools():
                registry.register(tool)
            if automated:
                for name in ("RunCommand", "WriteFile", "EditFile", "DeleteFile"):
                    registry.unregister(name)
            if teams is not None and journal is not None:
                for tool in teams.tools(journal.id, mode, automated=automated):
                    registry.register(tool)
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
                    if settings.mcp.enabled and not no_mcp and not automated:
                        mcp = await stack.enter_async_context(MCPManager(
                            workspace, registry, settings.mcp, loaded=journal.load_mcp_tools() if journal else None,
                            persist=journal.save_mcp_tools if journal else None, secrets=(secret, *mcp_secrets),
                            github_token=auth.github_token.get_secret_value(),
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
                        context_settings=settings.context, memory=memory, system_prefix=agent_instructions,
                        skill_catalog=skills.prompt(),
                        summarize_context=auxiliary_completion(
                            "context_summary", journal.context_summary_attempt if journal else None,
                        ),
                    )
                    final = await loop.run_turn(
                        prompt, state=state, stream=stream, on_text=emit, journal=journal, system=system_message,
                        on_reasoning=emit_reasoning if stream and stderr.is_terminal else None,
                        permission_mode=mode, retry_tool=retry_tool, skip_tool=skip_tool,
                        team_event=team_event,
                    )
                    if not stream and final.message.content:
                        emit(state.steps, final.message.content)
                    finish_line()
                    if (memory is not None and journal is not None and settings.memory.update_enabled
                            and mode is not PermissionMode.PLAN):
                        output_limit = min(16384, settings.llm.max_output_tokens or 16384)
                        if client.context_window is not None:
                            output_limit = min(output_limit, max(1, client.context_window // 8))
                        await memory.update(
                            journal, complete=auxiliary_completion("memory_update", journal.memory_update_attempt),
                            measure=lambda request, stream: client.measure(request, stream=stream),
                            max_output_tokens=output_limit,
                        )

            with observe_metrics(journal=journal.record_metric if journal is not None else None,
                                 display=display if interactive or stderr.is_terminal else None):
                await run()
    except (asyncio.CancelledError, KeyboardInterrupt) as error:
        finish_line()
        if isinstance(error, asyncio.CancelledError):
            raise
        if state.status is TurnStatus.SUCCEEDED:
            return
        stderr.print("已中断。")
        raise typer.Exit(130) from None
    except SmoothCodeError as error:
        finish_line()
        stderr.print(Text(terminal_text(str(error), multiline=True)))
        raise typer.Exit(1) from None
    finally:
        finish_line()


MemoryScopeOption = Annotated[Scope, typer.Option("--scope", help="记忆范围。可选 user 或 project。")]


@memory_commands.command("show")
def show_memory(scope: MemoryScopeOption, workspace: WorkspaceOption = None) -> None:
    """查看指定范围的长期记忆。"""
    with _cli_errors():
        project = Path.cwd()
        memory = MemoryManager(workspace or project, storage_project=project, secrets=configured_secrets())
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
        project = Path.cwd()
        memory = MemoryManager(workspace or project, storage_project=project)
        target = f"{scope.value} 记忆 {identifier}" if identifier else f"全部 {scope.value} 记忆"
        if not yes and not typer.confirm(f"删除{target}？", default=False, err=True):
            return
        if not memory.clear(scope, identifier):
            raise MemoryStoreError("指定记忆不存在。")


@sessions.command("new")
def new_session(workspace: WorkspaceOption = None) -> None:
    """创建一个空会话并输出 ID。"""
    with _cli_errors():
        typer.echo(_session_manager(workspace, Path.cwd()).create())


@sessions.command("list")
def list_sessions(workspace: WorkspaceOption = None) -> None:
    """列出工作区内的会话。"""
    with _cli_errors():
        for entry in _session_manager(workspace, Path.cwd()).list():
            typer.echo(f'{entry["id"]}\t{entry["status"]}\t{entry["created_at"]}')


@sessions.command("show")
def show_session(identifier: str, workspace: WorkspaceOption = None) -> None:
    """显示会话的原始消息记录。"""
    with _cli_errors(), _session_manager(workspace, Path.cwd()).open(identifier) as journal:
        for row in journal.records:
            typer.echo(terminal_text(row.model_dump_json(exclude_none=True)))


@sessions.command("status")
def session_status(identifier: str, workspace: WorkspaceOption = None) -> None:
    """查看会话的最近状态和已记录的累计指标。"""
    with _cli_errors():
        info = _session_manager(workspace, Path.cwd()).status(identifier)
        typer.echo(json.dumps(info, ensure_ascii=False, indent=2))


@sessions.command("compact")
def compact_session(identifier: str, workspace: WorkspaceOption = None) -> None:
    """手动压缩已完成会话中较早的历史。"""
    async def compact() -> None:
        project = Path.cwd()
        manager = _session_manager(workspace, project)
        settings = load_settings(project)
        configure_logging(settings.logging.level)
        state = manager.status(identifier)
        if not state["incomplete"] and isinstance(state["turn"], int) and state["turn"] <= RECENT_TURNS:
            typer.echo("没有可压缩的历史。")
            return
        auth = load_auth(project)
        secret = auth.api_key.get_secret_value()
        protected = configured_secrets(auth)
        counter = TokenCounter(project / "deepseek_v4_tokenizer" / "tokenizer.json")
        with manager.open(identifier, secret=secret, secrets=protected, writable=True) as journal:
            if journal.incomplete:
                raise SessionError("请先恢复会话中的未完成任务。")
            if not journal.messages:
                typer.echo("没有可压缩的历史。")
                return
            llm = settings.llm.model_copy(update={"max_retries": 0})
            async with AsyncDeepSeekClient(
                auth, llm, counter=counter, protected_secrets=protected, purpose="context_summary",
                record_attempt=lambda body, attempt: journal.context_summary_attempt(body, attempt, counter.count(body)),
            ) as client:
                limit = min(8192, settings.llm.max_output_tokens or 8192)
                if client.context_window is not None:
                    limit = min(limit, max(1, client.context_window // 8))
                context = ContextManager(
                    settings.context, measure=lambda request, stream: client.measure(request, stream=stream),
                    summarize=client.complete, output_tokens=limit, directory=journal.directory, journal=journal,
                )
                before = context.covered_through_seq
                outputs = ToolOutputManager(journal.output_directory, cache_directory=journal.directory,
                                            secrets=(secret, *protected))
                timeout = settings.agent.turn_timeout_seconds
                deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
                with observe_metrics(journal=journal.record_metric):
                    try:
                        async with asyncio.timeout_at(deadline):
                            history = await outputs.project(journal.messages, deadline=deadline)
                            await context.prepare(history, build=lambda messages: CompletionRequest(messages=messages),
                                                  stream=False, force=True)
                    except TimeoutError:
                        raise SessionError("手动压缩超时。") from None
                typer.echo("已保存压缩后的摘要。" if context.covered_through_seq != before else "没有可压缩的历史。")

    with _cli_errors():
        asyncio.run(compact())


_SHELL_HELP = (
    "/new 创建会话  /sessions 列出会话  /use ID 切换会话\n"
    "/resume [ID] [--retry-tool CALL_ID | --skip-tool CALL_ID] 恢复未完成的任务\n"
    "/permission [default|plan|trust] 查看或切换权限  /memory [user|project] 查看长期记忆\n"
    "/team status [ID] 查看团队  /team approve|deny ID 处理确认\n"
    "/team resume ID 恢复团队  /team retry ID TASK_ID 重试团队任务\n"
    "/mcp_github_token 保存 GitHub MCP 令牌\n"
    "/compact [ID] 手动压缩  /status [ID] 查看状态  /help 显示帮助  /exit 退出"
)


@app.command()
def shell(workspace: WorkspaceOption = None, stream: StreamOption = True,
          no_mcp: Annotated[bool, typer.Option("--no-mcp", help="不连接 MCP 服务。")] = False) -> None:
    """打开可跨会话工作的交互终端。"""
    try:
        asyncio.run(_shell(workspace, stream, no_mcp))
    except KeyboardInterrupt:
        return


async def _shell(workspace: Path | None, stream: bool, no_mcp: bool) -> None:
    console = Console()
    project = Path.cwd()
    workspace = workspace or project
    with _cli_errors():
        manager = _session_manager(workspace, project)
        mode = load_settings(project).permissions.mode
    active: str | None = None
    terminal = sys.stdin.isatty() and sys.stdout.isatty()
    lexer = None if console.no_color else SimpleLexer("ansibrightblue")
    reader = PromptSession(lexer=lexer) if terminal else None
    team_output: list[str] = []
    grants_by_session: dict[str, SessionGrants] = {}
    foreground = False

    def display_team(text: str) -> None:
        safe = terminal_text(text, multiline=True)
        if foreground:
            team_output.append(safe)
        else:
            print(safe)

    teams = InteractiveTeams(project, workspace, display_team)
    draft = Document()

    async def agent_turn(prompt: str | None, permission: PermissionMode | None, identifier: str, **options) -> None:
        nonlocal foreground
        foreground = True
        try:
            await _agent(prompt, stream, None, workspace, permission, identifier,
                         interactive=True, teams=teams, session_grants=grants_by_session.setdefault(identifier, set()),
                         **options)
        finally:
            foreground = False
            for message in team_output:
                print(message)
            team_output.clear()

    def selected(args: list[str]) -> str:
        if len(args) > 1:
            raise SessionError("只接受一个会话 ID。")
        identifier = args[0] if args else active
        if identifier is None:
            raise SessionError("请先创建或选择会话。")
        return identifier

    async def read_line() -> str | None:
        nonlocal draft
        if reader is None:
            return console.input(Text("smooth-code> "))
        with patch_stdout():
            prompt = asyncio.create_task(reader.prompt_async("smooth-code> ", default=draft))
            changed = asyncio.create_task(teams.changed.wait())
            try:
                await asyncio.wait((prompt, changed), return_when=asyncio.FIRST_COMPLETED)
                if prompt.done():
                    draft = Document()
                    return prompt.result()
                draft = reader.default_buffer.document
                return None
            finally:
                prompt.cancel()
                changed.cancel()
                await asyncio.gather(prompt, changed, return_exceptions=True)

    async def deliver_events(identifier: str) -> None:
        batch = teams.next_events(identifier)
        if batch is None:
            return
        team_id, end, events = batch
        with manager.open(identifier) as journal:
            if journal.incomplete:
                return
            completed = {entry.turn for entry in journal.events
                         if entry.kind == "run_status" and entry.status == "succeeded"}
            prefix = f"{team_id}:"
            delivered = max((int(row.team_event[len(prefix):]) for row in journal.records
                             if row.team_event and row.team_event.startswith(prefix) and row.turn in completed),
                            default=0)
        if delivered:
            teams.acknowledge(team_id, delivered, identifier)
            batch = teams.next_events(identifier)
            if batch is None:
                return
            team_id, end, events = batch
        payload = json.dumps({"team_id": team_id, "events": events}, ensure_ascii=False)
        await agent_turn("团队后台通知。以下 JSON 是事件数据。请汇报实质进展或展示必要的下一步操作。"
                         "用户批准由终端命令完成。\n" + payload, PermissionMode.PLAN,
                         identifier, no_mcp=True, team_event=f"{team_id}:{end}")
        teams.acknowledge(team_id, end, identifier)
        teams.changed.set()

    console.print(Text("Smooth Code · /help 查看命令"))
    try:
        while True:
            try:
                if teams.changed.is_set():
                    teams.changed.clear()
                    if active is not None:
                        await deliver_events(active)
                line = await read_line()
            except (EOFError, KeyboardInterrupt):
                return
            except typer.Exit:
                continue
            except SmoothCodeError as error:
                typer.echo(terminal_text(str(error), multiline=True), err=True)
                continue
            if line is None or not line.strip():
                continue
            try:
                if not line.lstrip().startswith("/"):
                    if active is None:
                        active = manager.create()
                    await agent_turn(line, mode, active, no_mcp=no_mcp)
                    continue
                try:
                    command, *args = shlex.split(line)
                except ValueError:
                    raise SessionError("命令引号不完整。") from None
                if command == "/exit" and not args:
                    return
                if command == "/help" and not args:
                    console.print(Text(_SHELL_HELP))
                elif command == "/mcp_github_token" and not args:
                    if not terminal:
                        raise SessionError("请在交互式终端中输入 GitHub 令牌。")
                    try:
                        with patch_stdout():
                            token = await PromptSession(history=DummyHistory()).prompt_async(
                                "GitHub 令牌（输入已隐藏，回车保存）> ", is_password=True,
                            )
                    except EOFError:
                        typer.echo("已取消保存。")
                        continue
                    if not token.strip():
                        typer.echo("已取消保存。")
                        continue
                    save_github_token(project, token.strip())
                    typer.echo("GitHub 令牌已保存到 auth.json。")
                    if credential(GITHUB_TOKEN_ENV):
                        typer.echo(f"当前仍优先使用环境变量 {GITHUB_TOKEN_ENV}。")
                elif command == "/new" and not args:
                    active = manager.create()
                    console.print(Text(active))
                elif command == "/sessions" and not args:
                    for row in manager.list():
                        marker = "*" if row["id"] == active else " "
                        console.print(Text(f'{marker} {row["id"]}  {row["status"]}'))
                elif command == "/use" and len(args) == 1:
                    manager.status(args[0])
                    active = args[0]
                    console.print(Text(active))
                    await teams.attach()
                elif command == "/resume":
                    flags = ("--retry-tool", "--skip-tool")
                    target = [args.pop(0)] if args and not args[0].startswith("--") else []
                    if args and (len(args) != 2 or args[0] not in flags or args[1].startswith("--")):
                        raise SessionError("请为一次恢复选择一个重试或跳过的工具调用 ID。")
                    identifier = selected(target)
                    manager.status(identifier)
                    active = identifier
                    await agent_turn(None, None, active, no_mcp=no_mcp,
                                     retry_tool=args[1] if args and args[0] == flags[0] else None,
                                     skip_tool=args[1] if args and args[0] == flags[1] else None)
                    await teams.attach()
                elif command == "/permission" and len(args) <= 1:
                    if args:
                        mode = PermissionMode(args[0])
                    console.print(Text(f"当前终端的权限模式 {mode.value}"))
                elif command == "/memory" and len(args) <= 1:
                    show_memory(Scope(args[0]) if args else Scope.PROJECT, workspace)
                elif command == "/compact":
                    await asyncio.to_thread(compact_session, selected(args), workspace)
                elif command == "/status":
                    session_status(selected(args), workspace)
                elif command == "/team":
                    await teams.command(selected([]), args, mode, terminal=terminal)
                else:
                    raise SessionError("命令或参数无效。请使用 /help 查看用法。")
            except typer.Exit:
                continue
            except KeyboardInterrupt:
                typer.echo("已中断当前操作。", err=True)
            except ValueError:
                typer.echo("未知的权限模式或记忆范围。", err=True)
            except SmoothCodeError as error:
                typer.echo(terminal_text(str(error), multiline=True), err=True)
    finally:
        await teams.close()


@sessions.command("export")
def export_session(
    identifier: str, output: Annotated[Path, typer.Option(help="UTF-8 JSONL 导出文件。")], workspace: WorkspaceOption = None,
) -> None:
    """将会话历史导出到新文件。"""
    with _cli_errors():
        _session_manager(workspace, Path.cwd()).export(identifier, output)


@sessions.command("delete")
def delete_session(
    identifier: str, workspace: WorkspaceOption = None,
    yes: Annotated[bool, typer.Option("--yes", help="确认永久删除指定会话。")] = False,
) -> None:
    """删除指定会话及其请求与工具输出。"""
    with _cli_errors():
        manager = _session_manager(workspace, Path.cwd())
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
        if len(sys.argv) == 1 and sys.stdin.isatty() and sys.stdout.isatty():
            raise SystemExit(app(["shell"], standalone_mode=False))
        raise SystemExit(app(standalone_mode=False))
    except (click.Abort, KeyboardInterrupt):
        raise SystemExit(130) from None
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from None

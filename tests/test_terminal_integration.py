import asyncio
import json
import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import pytest
from prompt_toolkit.document import Document
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import AgentSettings, LLMSettings, MemorySettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import AssistantMessage, CompletionResponse, FunctionDefinition, ToolDefinition, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.security.models import Operation, PermissionMode, ToolAccess
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.base import Tool


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix="smooth-code-terminal-") as directory:
        yield Path(directory)


def _response(content=None, *, calls=(), usage=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": identifier, "type": "function", "function": {"name": name, "arguments": "{}"}}
            for identifier, name in calls
        ]
    payload = {"id": "reply", "model": "deepseek-flash", "choices": [{
        "index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop",
    }]}
    if usage is not None:
        payload["usage"] = usage
    return httpx.Response(200, json=payload)


def _tool(name, handler, operation=Operation.PURE, *, parallel=True):
    return Tool(ToolDefinition(function=FunctionDefinition(name=name)), handler,
                access=ToolAccess(operation, parallel_safe=parallel))


def _model_result(request):
    return [message["tool_call_id"] for message in json.loads(request.content)["messages"] if message["role"] == "tool"]


def test_parallel_results_are_persisted_on_completion_and_sent_in_call_order(workspace, auth):
    manager = SessionManager(workspace)
    identifier = manager.create()
    trace = []
    calls = [("slow", "one"), ("fast", "two"), ("barrier", "ordered"), ("tail", "one")]
    usage = {"prompt_tokens": 13, "completion_tokens": 3, "total_tokens": 16}
    attempts = 0

    def provider(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429)
        if attempts == 2:
            return _response(calls=calls, usage=usage)
        assert _model_result(request) == [identifier for identifier, _ in calls]
        return _response("done", usage=usage)

    async def run(journal):
        release = asyncio.Event()
        started = asyncio.Event()

        async def one(_):
            if release.is_set():
                assert trace == ["fast", "slow", "barrier"]
                trace.append("tail")
                return "tail"
            started.set()
            await asyncio.wait_for(release.wait(), 1)
            trace.append("slow")
            return "slow"

        async def two(_):
            await asyncio.wait_for(started.wait(), 1)
            trace.append("fast")
            release.set()
            return "fast"

        async def barrier(_):
            assert trace == ["fast", "slow"]
            trace.append("barrier")
            return "barrier"

        async def no_wait(_):
            pass

        async with AsyncDeepSeekClient(auth, LLMSettings(max_retries=1),
                                      transport=httpx.MockTransport(provider), sleep=no_wait) as client:
            loop = AgentLoop(client, AgentSettings(),
                             [_tool("one", one), _tool("two", two), _tool("ordered", barrier, parallel=False)])
            state = TurnState()
            await loop.run_turn("private-input-marker", state=state, journal=journal, stream=False)
            assert state.status is TurnStatus.SUCCEEDED
        assert [row.message.tool_call_id for row in journal.records if row.message.role == "tool"] == [
            "fast", "slow", "barrier", "tail",
        ]
        # Status reads the persisted metadata without acquiring the writer lock held above.
        info = manager.status(identifier)
        assert info["status"] == "succeeded"
        metrics = info["metrics"]
        assert metrics["agent_steps"] == 2
        assert (metrics["llm_attempts"], metrics["llm_succeeded"], metrics["llm_failed"]) == (3, 2, 1)
        assert metrics["provider_tokens"] == {"prompt_tokens": 26, "completion_tokens": 6, "total_tokens": 32}
        assert metrics["estimated_input_tokens"] > 0 and metrics["llm_elapsed_ms"] >= 0
        assert (metrics["tool_calls"], metrics["tool_succeeded"], metrics["tool_failed"]) == (4, 4, 0)
        raw_events = (journal.directory / "events.jsonl").read_text(encoding="utf-8")
        assert "private-input-marker" not in raw_events and auth.api_key.get_secret_value() not in raw_events
        assert '"label":"other"' in raw_events and '"label":"ordered"' not in raw_events

    with manager.open(identifier, writable=True) as journal:
        asyncio.run(run(journal))


def test_parallel_recovery_reuses_fast_result_after_cancellation(workspace, auth):
    manager = SessionManager(workspace)
    identifier = manager.create()
    executions = []

    async def interrupted(journal):
        slow_started = asyncio.Event()
        fast_finished = asyncio.Event()

        async def slow(_):
            executions.append("slow_started")
            slow_started.set()
            await asyncio.Future()

        async def fast(_):
            await slow_started.wait()
            executions.append("fast_finished")
            fast_finished.set()
            return "first completion"

        transport = httpx.MockTransport(lambda _: _response(calls=[("slow", "reader_a"), ("fast", "reader_b")]))
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=transport) as client:
            loop = AgentLoop(client, AgentSettings(), [_tool("reader_a", slow), _tool("reader_b", fast)])
            turn = asyncio.create_task(loop.run_turn("parallel", state=TurnState(), stream=False, journal=journal))
            await asyncio.wait_for(fast_finished.wait(), 1)
            assert [call.id for call in journal.pending()] == ["slow"]
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn

    async def resume(journal):
        async def slow(_):
            executions.append("slow_replayed")
            return "slow complete"

        async def fast(_):
            pytest.fail("The committed tool result must not be replayed")

        def provider(request):
            assert _model_result(request) == ["slow", "fast"]
            return _response("resumed")

        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(provider)) as client:
            loop = AgentLoop(client, AgentSettings(), [_tool("reader_a", slow), _tool("reader_b", fast)])
            await loop.run_turn(None, state=TurnState(), stream=False, journal=journal)

    with manager.open(identifier, writable=True) as journal:
        asyncio.run(interrupted(journal))
    with manager.open(identifier, writable=True) as journal:
        asyncio.run(resume(journal))
    assert executions == ["slow_started", "fast_finished", "slow_replayed"]
    assert manager.status(identifier)["metrics"]["tool_cancelled"] == 1


def test_shell_switches_sessions_and_only_overrides_new_turn_permissions(workspace, monkeypatch, agent_project):
    calls = []

    async def agent(prompt, stream, system, path, mode, identifier, **options):
        calls.append((prompt, mode, identifier, options))
        if prompt == "interrupted":
            raise cli.typer.Exit(130)

    monkeypatch.setattr(cli, "_agent", agent)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings())
    manager = SessionManager(workspace, storage_project=agent_project)
    another = manager.create()
    default_workspace = SessionManager(agent_project)
    local_session = default_workspace.create()
    lines = ["/permission plan", "first", "interrupted", "/status", f"/use {another}",
             "/permission trust", "/resume --skip-tool call123", "second", "/exit"]
    result = CliRunner().invoke(cli.app, ["shell", "--workspace", str(workspace)], input="\n".join(lines) + "\n")
    assert result.exit_code == 0, (result.exception, result.output)
    first, interrupted, resumed, second = calls
    assert first[:2] == ("first", PermissionMode.PLAN)
    assert first[2] == interrupted[2] != another
    assert resumed[:3] == (None, None, another) and resumed[3]["skip_tool"] == "call123"
    assert first[3]["session_grants"] is interrupted[3]["session_grants"]
    assert resumed[3]["session_grants"] is second[3]["session_grants"]
    assert first[3]["session_grants"] is not resumed[3]["session_grants"]
    assert not (workspace / "data" / "sessions").exists()
    assert {row["id"] for row in manager.list()} == {another, calls[0][2]}
    assert [row["id"] for row in default_workspace.list()] == [local_session]
    assert second[:3] == ("second", PermissionMode.TRUST, another)
    assert '"metrics": null' in result.stdout


def test_team_event_wakes_main_agent_and_restores_prompt_draft(workspace, monkeypatch, agent_project):
    class Teams:
        def __init__(self, *_):
            self.changed = asyncio.Event()
            self.events = []

        def next_events(self, identifier):
            return ("team_test", 1, self.events.copy()) if self.events else None

        def acknowledge(self, team_id, end, identifier):
            assert (team_id, end) == ("team_test", 1)
            self.events.clear()

        async def close(self):
            assert not self.events

    calls = []
    draft = Document("a partially typed prompt", cursor_position=9)
    terminal = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stdin=terminal, stdout=terminal))
    monkeypatch.setattr(cli, "InteractiveTeams", Teams)
    monkeypatch.setattr(cli, "patch_stdout", nullcontext)

    class Reader:
        attempts = 0
        default_buffer = SimpleNamespace(document=draft)

        def __init__(self, *, lexer):
            assert lexer.lex_document(draft)(0) == [("ansibrightblue", draft.lines[0])]

        async def prompt_async(self, _, *, default):
            self.attempts += 1
            if self.attempts == 1:
                return "Start a team"
            if self.attempts == 2:
                teams = calls[0][2]
                teams.events.append("A teammate completed its task")
                teams.changed.set()
                await asyncio.Future()
            assert default == draft
            return "/exit"

    async def agent(prompt, stream, system, path, mode, identifier, *, teams, team_event=None, **options):
        calls.append((prompt, mode, teams, team_event))

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(cli, "PromptSession", Reader)
    monkeypatch.setattr(cli, "_agent", agent)
    asyncio.run(cli._shell(workspace, False, True))
    assert len(calls) == 2
    assert "A teammate completed its task" in calls[1][0]
    assert calls[1][1] is PermissionMode.PLAN and calls[1][3] == "team_test:1"


@pytest.mark.parametrize(("terminal", "no_color"), [(False, False), (True, False), (True, True)])
def test_shell_streams_answer_and_shows_only_safe_tool_progress(
    workspace, auth, monkeypatch, agent_project, terminal, no_color, empty_skill_catalog,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    if terminal:
        console = cli.Console
        monkeypatch.setattr(cli, "Console", lambda **options: console(
            force_terminal=True, force_interactive=True, color_system="256", **options,
        ))
    tool_name = "calculator"
    arguments = json.dumps({"operation": "multiply", "a": 17, "b": 23})
    instructions = agent_project / "AGENTS.md"
    instructions.write_text("起始项目规则", encoding="utf-8")
    turn = 0

    def provider(request):
        nonlocal turn
        turn += 1
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["messages"][0] == {
            "role": "system", "content": "起始项目规则" if turn <= 2 else "修改后的项目规则",
        }
        if turn == 1:
            instructions.write_text("修改后的项目规则", encoding="utf-8")
            delta = {"content": "正在计算", "reasoning_content": "再计算\x1b[2J", "tool_calls": [{
                "index": 0, "id": "calculation", "type": "function",
                "function": {"name": tool_name, "arguments": arguments},
            }, {
                "index": 1, "id": "division", "type": "function",
                "function": {"name": tool_name, "arguments": '{"operation":"divide","a":1,"b":0}'},
            }]}
            reason = "tool_calls"
        elif turn == 2:
            delta, reason = {"content": "## 答案 391"}, "stop"
        else:
            delta, reason = {"content": "继续对话"}, "stop"
        chunk = {"id": "stream", "model": "deepseek-flash", "choices": [
            {"index": 0, "delta": delta, "finish_reason": reason},
        ]}
        prefix = ""
        if turn == 1:
            reasoning = chunk | {"choices": [{"index": 0, "delta": {"reasoning_content": "先检查条件，"}}]}
            prefix = f"data: {json.dumps(reasoning)}\n\n"
        return httpx.Response(200, text=f"{prefix}data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(enabled=False)))
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **options: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(provider), **options,
    ))
    result = CliRunner().invoke(cli.app, ["shell", "--workspace", str(workspace), "--no-mcp"],
                                input="计算\n继续\n/exit\n")
    assert result.exit_code == 0, (result.exception, result.output)
    ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    stdout, stderr, combined = (ansi.sub("", output) for output in (result.stdout, result.stderr, result.output))
    assert turn == 3 and "继续对话" in stdout
    assert "正在计算" in stdout and "答案 391" in stdout
    assert ("## 答案 391" in stdout) is not terminal
    assert "工具 calculator · 开始" in stderr and "工具 calculator · 完成" in stderr
    assert "工具 calculator · 失败" in stderr
    assert arguments not in stderr and "calculator" not in stdout
    reasoning = "先检查条件，再计算\\x1b[2J"
    assert reasoning not in stdout
    if terminal:
        assert f"{reasoning}\n" in stderr
        assert combined.index(reasoning) < combined.index("正在计算") < combined.index("工具 calculator · 开始")
    else:
        assert reasoning not in stderr
    if terminal and not no_color:
        assert "\x1b[38;5;214m先检查条件，" in result.stderr
        assert "\x1b[32m工具 calculator · 开始" in result.stderr
        assert "\x1b[32m工具 calculator · 完成" in result.stderr
        assert "\x1b[31m工具 calculator · 失败" in result.stderr
    else:
        assert "\x1b[" not in result.stderr


def test_manual_compaction_overrides_threshold_without_appending_a_turn(workspace, auth, monkeypatch, agent_project):
    manager = SessionManager(workspace, storage_project=agent_project)
    identifier = manager.create()
    with manager.open(identifier, writable=True) as journal:
        for turn in range(6):
            journal.begin(UserMessage(content="old " * 2500 if turn == 0 else f"turn {turn}"),
                          PermissionMode.DEFAULT, None)
            journal.response(CompletionResponse(id="reply", model="deepseek-flash",
                                                 message=AssistantMessage(content="done"), finish_reason="stop"),
                             context=True)
            journal.status("succeeded")
        transcript = journal.directory / "transcript.jsonl"
        original = transcript.read_bytes()
    expected = {
        "用户目标": "保留历史", "关键技术概念": [], "文件与代码": [], "错误与修复": [], "问题解决过程": [],
        "用户消息": [], "待办任务": [], "当前工作": "", "下一步": [], "关键决策与约束": [], "工具调用摘要": [],
    }
    requests = []

    def provider(request):
        requests.append(json.loads(request.content))
        return _response(json.dumps(expected, ensure_ascii=False))

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings())
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **options: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(provider), **options,
    ))
    args = ["session", "compact", identifier, "--workspace", str(workspace)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0 and "已保存" in result.stdout, (result.exception, result.output)
    repeated = CliRunner().invoke(cli.app, args)
    assert repeated.exit_code == 0 and "没有可压缩" in repeated.stdout
    assert len(requests) == 1 and requests[0]["response_format"] == {"type": "json_object"}
    assert transcript.read_bytes() == original
    info = manager.status(identifier)
    assert info["turn"] == 6 and info["metrics"]["context_compactions"] == 1
    assert info["metrics"]["agent_steps"] == 0

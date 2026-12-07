import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import AgentSettings, LLMSettings, PermissionSettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.security.models import Approval, PermissionMode
from smooth_code.tools.base import Tool
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.calculator import CALCULATOR
from smooth_code.utils.exceptions import ProtocolError, StepLimitError, TurnTimeoutError


def calculator_call(call_id, *, operation="multiply", a=17, b=23):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "calculator", "arguments": json.dumps(dict(operation=operation, a=a, b=b))},
    }


def answer(http_request, message, finish_reason):
    payload = json.loads(http_request.content)
    envelope = {"id": "response", "model": "deepseek-flash"}
    if not payload["stream"]:
        choice = {"index": 0, "message": message | {"role": "assistant"}, "finish_reason": finish_reason}
        return httpx.Response(200, json=envelope | {"choices": [choice]})

    tools = message.get("tool_calls", [])
    chunk = message | {"tool_calls": [tool | {"index": index} for index, tool in enumerate(tools)]}
    data_chunk = envelope | {"choices": [{"index": 0, "delta": chunk}]}
    end_chunk = envelope | {"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
    body = f": keep-alive\n\ndata: {json.dumps(data_chunk)}\n\ndata: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n"
    return httpx.Response(200, content=body.encode())


@pytest.mark.parametrize("stream", [False, True])
def test_calculator_batches_and_reasoning_round_trip(auth, stream):
    payloads = []
    events = []
    replies = iter([
        ({"content": "先计算", "reasoning_content": "保留推理", "tool_calls": [
            calculator_call("product"), calculator_call("difference", operation="subtract", a=50, b=8),
        ]}, "tool_calls"),
        ({"tool_calls": [calculator_call("sum", operation="add", a=391, b=42)]}, "tool_calls"),
        ({"content": "结果是 433。"}, "stop"),
    ])

    class ObservedStream(httpx.AsyncByteStream):
        def __init__(self, body):
            self.body = body

        async def __aiter__(self):
            separator = b"\n\ndata: "
            keep_alive, chunk, rest = self.body.split(separator, 2)
            yield keep_alive + separator + chunk + b"\n\n"
            assert events == [("reasoning", 1, "保留推理"), ("text", 1, "先计算")]
            yield b"data: " + rest

    def respond(request):
        payloads.append(json.loads(request.content))
        response = answer(request, *next(replies))
        if stream and len(payloads) == 1:
            return httpx.Response(200, stream=ObservedStream(response.content))
        return response

    state = TurnState(messages=[SystemMessage(content="用中文回答。")])

    async def run():
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            agent = AgentLoop(client, AgentSettings(), [CALCULATOR])
            return await agent.run_turn("计算 17 × 23 加上 50 − 8。", state=state, stream=stream,
                                        on_text=lambda step, text: events.append(("text", step, text)),
                                        on_reasoning=lambda step, text: events.append(("reasoning", step, text)))

    response = asyncio.run(run())
    assert state.status is TurnStatus.SUCCEEDED
    assert state.steps == 3
    assert response.message.content == "结果是 433。"
    assert events == ([
        ("reasoning", 1, "保留推理"), ("text", 1, "先计算"), ("text", 3, "结果是 433。"),
    ] if stream else [])
    assert payloads[0]["tools"][0]["function"]["name"] == "calculator"
    assert "tool_choice" not in payloads[0]
    assert payloads[1]["messages"][2]["reasoning_content"] == "保留推理"
    assert payloads[2]["messages"][2]["tool_calls"][0]["id"] == "product"
    results = [message for message in payloads[2]["messages"] if message["role"] == "tool"]
    assert [(item["tool_call_id"], json.loads(item["content"])) for item in results] == [
        ("product", {"ok": True, "result": 391}), ("difference", {"ok": True, "result": 42}),
        ("sum", {"ok": True, "result": 433}),
    ]


def test_tool_errors_are_returned_to_model_in_call_order(auth):
    calls = [
        {"id": "unknown", "function": {"name": "other", "arguments": "{}"}},
        {"id": "json", "function": {"name": "calculator", "arguments": "[17, 23]"}},
        calculator_call("boolean", a=True),
        calculator_call("string", a="17"),
        calculator_call("zero", operation="divide", a=1, b=0),
        calculator_call("overflow", a=1e308, b=1e308),
    ]

    def respond(request):
        if len(json.loads(request.content)["messages"]) == 1:
            return answer(request, {"tool_calls": calls}, "tool_calls")
        return answer(request, {"content": "参数需要更正。"}, "stop")

    state = TurnState()

    async def run():
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            return await AgentLoop(client, AgentSettings(), [CALCULATOR]).run_turn("计算", state=state, stream=False)

    assert asyncio.run(run()).message.content == "参数需要更正。"
    results = [message for message in state.messages if isinstance(message, ToolMessage)]
    assert [(msg.tool_call_id, json.loads(msg.content)) for msg in results] == [
        ("unknown", {"ok": False, "error": "unknown_tool"}),
        ("json", {"ok": False, "error": "invalid_arguments"}),
        ("boolean", {"ok": False, "error": "invalid_arguments"}),
        ("string", {"ok": False, "error": "invalid_arguments"}),
        ("zero", {"ok": False, "error": "division_by_zero"}),
        ("overflow", {"ok": False, "error": "numeric_overflow"}),
    ]


@pytest.mark.parametrize(("case", "error", "status"), [
    ("limit", StepLimitError, TurnStatus.STEP_LIMIT),
    ("duplicate_batch", ProtocolError, TurnStatus.FAILED),
    ("duplicate_history", ProtocolError, TurnStatus.FAILED),
    ("missing_calls", ProtocolError, TurnStatus.FAILED),
])
def test_invalid_batches_stop_before_running_tools(auth, case, error, status):
    history = []
    calls = [calculator_call("id")]
    if case == "duplicate_batch":
        calls.append(calculator_call("id"))
    elif case == "duplicate_history":
        history = [UserMessage(content="上次的问题"), AssistantMessage(tool_calls=calls),
                   ToolMessage(tool_call_id="id", content="{}"), AssistantMessage(content="完成")]
    elif case == "missing_calls":
        calls.clear()
    state = TurnState(messages=history.copy())

    async def must_not_run(_arguments):
        pytest.fail("An invalid or unreturnable batch must not execute tools.")

    def respond(request):
        return answer(request, {"tool_calls": calls}, "tool_calls")

    async def run():
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            settings = AgentSettings(max_steps=1 if case == "limit" else 2)
            agent = AgentLoop(client, settings, [Tool(CALCULATOR.definition, must_not_run, CALCULATOR.access)])
            with pytest.raises(error):
                await agent.run_turn("计算", state=state, stream=False)

    asyncio.run(run())
    assert state.status is status
    assert state.steps == 1
    assert state.messages == [*history, UserMessage(content="计算")]


class HangingStream(httpx.AsyncByteStream):
    def __init__(self, entered):
        self.entered = entered
        self.closed = False

    async def __aiter__(self):
        yield (b'data: {"id":"x","model":"deepseek-flash","choices":[{"index":0,'
               b'"delta":{"content":"partial"}}]}\n\n')
        self.entered.set()
        await asyncio.Future()

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_or_cancellation_closes_open_response(auth, cancel):
    async def run():
        entered = asyncio.Event()
        response_stream = HangingStream(entered)
        emitted = []
        state = TurnState()

        def respond(_request):
            return httpx.Response(200, stream=response_stream)

        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            settings = AgentSettings(turn_timeout_seconds=10.0 if cancel else 0.1)
            agent = AgentLoop(client, settings, [CALCULATOR])
            task = asyncio.create_task(agent.run_turn("hello", state=state, on_text=lambda _, text: emitted.append(text)))
            if cancel:
                await asyncio.wait_for(entered.wait(), 1)
                task.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else TurnTimeoutError):
                await task
            assert response_stream.closed
        assert emitted == ["partial"]
        assert state.status is (TurnStatus.CANCELLED if cancel else TurnStatus.TIMED_OUT)
        assert state.messages == [UserMessage(content="hello")]

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["success", "execution_timeout", "cancel"])
def test_turn_deadline_pauses_for_approval_and_resumes_afterward(auth, monkeypatch, outcome):
    from smooth_code.tools import commands

    calls = []
    state = TurnState()

    async def run(workspace):
        waiting, decision = asyncio.Event(), asyncio.Event()

        async def confirm(_request):
            waiting.set()
            await decision.wait()
            return Approval.ONCE

        async def execute(executable, args, cwd, timeout, *, env):
            calls.append(args)
            if outcome == "execution_timeout":
                await asyncio.Future()
            return {"exit_code": 0}

        def respond(request):
            if json.loads(request.content)["messages"][-1]["role"] == "tool":
                return answer(request, {"content": "done"}, "stop")
            call = calculator_call("command")
            call["function"] = {"name": "RunCommand", "arguments": '{"executable":"python","args":["-c","pass"]}'}
            return answer(request, {"tool_calls": [call]}, "tool_calls")

        monkeypatch.setattr(commands, "_run_process", execute)
        registry = create_tool_registry(workspace, confirm=confirm)
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            agent = AgentLoop(client, AgentSettings(turn_timeout_seconds=0.3), registry)
            task = asyncio.create_task(agent.run_turn("run", state=state, stream=False))
            try:
                await asyncio.wait_for(waiting.wait(), 2)
                await asyncio.sleep(0.4)
                assert not task.done() and not calls
                if outcome == "cancel":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert not calls and state.status is TurnStatus.CANCELLED
                    return
                decision.set()
                if outcome == "execution_timeout":
                    with pytest.raises(TurnTimeoutError):
                        await asyncio.wait_for(asyncio.shield(task), 2)
                    assert state.status is TurnStatus.TIMED_OUT
                else:
                    assert (await asyncio.wait_for(asyncio.shield(task), 2)).message.content == "done"
                assert calls == [["-c", "pass"]]
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    with TemporaryDirectory(prefix="smooth-code-approval-") as directory:
        asyncio.run(run(Path(directory)))


def test_backoff_respects_turn_deadline(auth):
    requests = []
    delays = []

    def respond(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "9"})

    async def sleep(delay):
        delays.append(delay)
        await asyncio.sleep(delay)

    async def run():
        transport = httpx.MockTransport(respond)
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=transport, sleep=sleep) as client:
            state = TurnState()
            agent = AgentLoop(client, AgentSettings(turn_timeout_seconds=0.1), [CALCULATOR])
            with pytest.raises(TurnTimeoutError):
                await agent.run_turn("hello", state=state, stream=False)
            assert state.steps == 1
            assert state.status is TurnStatus.TIMED_OUT

    asyncio.run(run())
    assert len(requests) == 1
    assert delays == [9]


def test_successful_http_retry_counts_as_one_model_step(auth):
    replies = iter([429, 200])
    delays = []

    def respond(request):
        if next(replies) == 429:
            return httpx.Response(429)
        return answer(request, {"content": "重试成功。"}, "stop")

    async def sleep(delay):
        delays.append(delay)

    async def run():
        transport = httpx.MockTransport(respond)
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=transport, sleep=sleep) as client:
            state = TurnState()
            agent = AgentLoop(client, AgentSettings(max_steps=1), [CALCULATOR])
            result = await agent.run_turn("hello", state=state)
            assert state.steps == 1
            assert state.status is TurnStatus.SUCCEEDED
            assert result.message.content == "重试成功。"

    asyncio.run(run())
    assert delays == [1]


def test_timeout_during_tool_batch_leaves_no_partial_tool_history(auth):
    completed = []

    async def execute(arguments):
        if not completed:
            completed.append(await CALCULATOR.run(arguments))
            return completed[0]
        try:
            await asyncio.Future()
        finally:
            completed.append("closed")

    def respond(request):
        return answer(request, {"tool_calls": [calculator_call("first"), calculator_call("second")]}, "tool_calls")

    state = TurnState()

    async def run():
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
            agent = AgentLoop(client, AgentSettings(turn_timeout_seconds=0.1),
                              [Tool(CALCULATOR.definition, execute, CALCULATOR.access)])
            with pytest.raises(TurnTimeoutError):
                await agent.run_turn("计算", state=state, stream=False)

    asyncio.run(run())
    assert completed == [391, "closed"]
    assert state.status is TurnStatus.TIMED_OUT
    assert state.messages == [UserMessage(content="计算")]


@pytest.mark.parametrize("stream", [False, True])
def test_cli_agent_displays_text_without_tool_payload(monkeypatch, auth, stream, agent_project, empty_skill_catalog):
    replies = iter([
        ({"content": "正在计算\x1b[2J", "reasoning_content": "keep private", "tool_calls": [calculator_call("private_id")]},
         "tool_calls"),
        ({"content": "391"}, "stop"),
    ])

    def respond(request):
        assert json.loads(request.content)["messages"][0] == {"role": "system", "content": "中文"}
        return answer(request, *next(replies))

    monkeypatch.setattr(cli, "load_auth", lambda _root: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _root: Settings())
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(respond), **kwargs,
    ))
    options = [] if stream else ["--no-stream"]
    result = CliRunner().invoke(cli.app, ["agent", "compute", "--system", "中文", "--no-session", "--no-mcp", *options])
    assert result.exit_code == 0, result.exception
    assert result.stdout == ("正在计算\\x1b[2J\n391\n" if stream else "391\n")
    assert result.stderr == ""


def test_cli_agent_ctrl_c(monkeypatch):
    def interrupt(_root):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "load_auth", interrupt)
    result = CliRunner().invoke(cli.app, ["agent", "hello"])
    assert result.exit_code == 130
    assert "已中断" in result.stderr


def test_cli_agent_finishes_reasoning_line_on_interrupt(monkeypatch, auth, agent_project, empty_skill_catalog):
    console = cli.Console
    monkeypatch.setattr(cli, "Console", lambda **options: console(
        force_terminal=True, no_color=True, **options,
    ))
    monkeypatch.setattr(cli, "load_auth", lambda _: auth)

    async def interrupt(self, prompt, *, on_reasoning, **options):
        on_reasoning(1, "正在思考")
        raise KeyboardInterrupt

    monkeypatch.setattr(AgentLoop, "run_turn", interrupt)
    result = CliRunner().invoke(cli.app, ["agent", "compute", "--no-session", "--no-mcp"])
    assert result.exit_code == 130
    assert result.stdout == ""
    assert result.stderr == "正在思考\n已中断。\n"


def test_cli_workspace_tools_are_selectable_and_return_results(monkeypatch, auth, empty_skill_catalog):
    expected = {
        "calculator", "ReadFile", "WriteFile", "EditFile", "DeleteFile", "ListDirectory",
        "SearchFiles", "SearchText", "RunCommand", "ReadToolOutput",
        "GitStatus", "GitDiff", "FindDefinition", "FindReferences", "GetDiagnostics", "GetPythonPackageVersion",
    }

    def respond(request):
        payload = json.loads(request.content)
        assert {tool["function"]["name"] for tool in payload["tools"]} == expected
        assert "tool_choice" not in payload
        messages = payload["messages"]
        if messages[-1]["role"] == "user":
            name, call_id, arguments = "WriteFile", "write", {"path": "note.txt", "content": "测试内容"}
        elif messages[-1]["tool_call_id"] == "write":
            assert json.loads(messages[-1]["content"])["ok"]
            name, call_id, arguments = "ReadFile", "read", {"path": "note.txt"}
        else:
            assert messages[-1]["tool_call_id"] == "read"
            assert json.loads(messages[-1]["content"])["result"]["content"] == "测试内容"
            return answer(request, {"content": "已写入并确认。"}, "stop")
        return answer(request, {"tool_calls": [{
            "id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}, "tool_calls")

    monkeypatch.setattr(cli, "load_auth", lambda _root: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _root: Settings())
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(respond), **kwargs,
    ))
    with TemporaryDirectory(prefix="smooth-code-cli-workspace-") as directory:
        result = CliRunner().invoke(cli.app, ["agent", "创建笔记并读回确认", "--workspace", directory, "--no-session", "--no-mcp", "--no-stream"])
        assert result.exit_code == 0, result.exception
        assert result.stdout == "已写入并确认。\n"
        assert (Path(directory) / "note.txt").read_text(encoding="utf-8") == "测试内容"


@pytest.mark.parametrize("override", [False, True])
def test_cli_permission_mode_overrides_config(monkeypatch, auth, override):
    def respond(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
            assert messages[-1]["tool_call_id"] == "create"
            if override:
                assert result["ok"]
            else:
                assert result["error"] == "permission_plan_read_only"
            return answer(request, {"content": "完成。"}, "stop")
        return answer(request, {"tool_calls": [{
            "id": "create", "function": {"name": "WriteFile", "arguments": '{"path":"note.txt","content":"text"}'},
        }]}, "tool_calls")

    monkeypatch.setattr(cli, "load_auth", lambda _root: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _root: Settings(permissions=PermissionSettings(mode=PermissionMode.PLAN)))
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(respond), **kwargs,
    ))
    with TemporaryDirectory(prefix="smooth-code-cli-permissions-") as directory:
        flags = ["--permission-mode", "trust"] if override else []
        result = CliRunner().invoke(cli.app, ["agent", "创建笔记", "--workspace", directory, "--no-session", "--no-mcp", *flags])
        assert result.exit_code == 0, result.exception
        assert (Path(directory) / "note.txt").exists() is override

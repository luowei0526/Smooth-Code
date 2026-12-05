import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import AgentSettings, LLMSettings, MemorySettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState
from smooth_code.llm.base import (
    AssistantMessage, CompletionResponse, FunctionCall, FunctionDefinition, ToolCall, ToolDefinition, ToolMessage,
)
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.sessions import storage
from smooth_code.sessions.journal import SessionJournal
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.base import Tool
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.output_manager import SUMMARY_LIMIT, ToolOutputManager
from smooth_code.utils.exceptions import APIError, SessionError


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix="smooth-code-output-tests-") as directory:
        yield Path(directory).resolve()


def result(index, size, *, ok=True, char="字"):
    envelope = {"ok": ok, "result": ""} if ok else {"ok": False, "error": "bad_input", "result": ""}
    room = size - len(json.dumps(envelope, ensure_ascii=False))
    envelope["result"] = char * room
    return ToolMessage(tool_call_id=f"call-{index}", content=json.dumps(envelope, ensure_ascii=False))


def text_response(text):
    return CompletionResponse(id="model-result", model="deepseek-flash", finish_reason="stop",
                              message=AssistantMessage(content=text))


def project(manager, items, *, fresh=(), time_limit=20):
    async def run():
        return await manager.project(items, deadline=asyncio.get_running_loop().time() + time_limit, fresh=fresh)

    return asyncio.run(run())


@pytest.mark.parametrize(("sizes", "archived"), [
    ([50_000], []), ([50_001], [0]), ([50_000, 50_000], []),
    ([60_000, 30_000, 20_000], [0]), ([49_000, 26_000, 26_000], [0, 1]),
    ([30_000, 51_000, 6_000], [1]),
])
def test_thresholds_use_codepoints_order_and_actual_file_bytes(workspace, sizes, archived):
    raw = [result(index, size, ok=index != 0) for index, size in enumerate(sizes)]
    assert [len(message.content) for message in raw] == sizes
    manager = ToolOutputManager(workspace)
    processed = project(manager, raw)
    assert [message.tool_call_id for message in processed] == [message.tool_call_id for message in raw]
    for index, message in enumerate(processed):
        if index not in archived:
            assert message == raw[index]
            continue
        data = json.loads(message.content)
        assert data["archived"] and data["original_chars"] == sizes[index]
        assert data["ok"] is (index != 0)
        if index == 0:
            assert data["error"] == "bad_input"
        full = raw[index].content.encode("utf-8")
        assert data["file_bytes"] == len(full) > sizes[index]
        assert (workspace / data["path"]).read_bytes() == full
        assert len(data["summary"]) <= SUMMARY_LIMIT
    assert len(list(workspace.glob("output_*.txt"))) == len(archived)


def test_summary_budget_layering_and_cached_projection(workspace):
    archived = workspace / "tool_outputs"
    archived.mkdir()
    calls = []

    async def summarize(request):
        calls.append(request)
        assert request.tools is None and request.thinking is False
        assert len(request.messages[-1].content) < 25_000 and request.max_output_tokens <= 512
        # The whole batch has to be durable before the first summary request.
        assert len(list(archived.glob("*.txt"))) == 5
        return text_response(f"summary-{len(calls)}")

    items = [result(0, 510_000)] + [result(index, 52_000) for index in range(1, 5)]
    ids = tuple(message.tool_call_id for message in items)
    manager = ToolOutputManager(archived, cache_directory=workspace, summarize=summarize)
    processed = project(manager, items, fresh=ids)
    assert len(calls) == 6
    merged = calls[3].messages[-1].content
    assert all(f"summary-{index}" in merged for index in (1, 2, 3))
    assert [json.loads(message.content)["summary"] for message in processed[:3]] == ["summary-4", "summary-5", "summary-6"]
    assert "中间内容" in json.loads(processed[3].content)["summary"]
    reopened = ToolOutputManager(archived, cache_directory=workspace, summarize=summarize)
    assert project(reopened, items, fresh=ids) == processed
    assert len(calls) == 6


@pytest.mark.parametrize("failure", ["service", "timeout"])
def test_summary_failure_retains_deterministic_preview_and_full_output(workspace, failure):
    calls = []

    async def summarize(request):
        calls.append(request)
        if failure == "timeout":
            await asyncio.Future()
        raise APIError("summary failed")

    item = result(0, 51_000)
    manager = ToolOutputManager(workspace, summarize=summarize)
    data = json.loads(project(manager, [item], fresh=(item.tool_call_id,), time_limit=1.0)[0].content)
    assert len(calls) == 1 and "中间内容" in data["summary"]
    assert (workspace / data["path"]).read_bytes() == item.content.encode("utf-8")


def test_reader_character_lines_search_and_workspace_isolation(workspace):
    archived = workspace / "tool_outputs"
    archived.mkdir()
    payload = "字" * 8191 + "Needle\r\n中\nlast needle"
    (archived / "saved.txt").write_bytes(payload.encode("utf-8"))
    (workspace / "outside.txt").write_text("outside", encoding="utf-8")
    registry = create_tool_registry(workspace, output_directory=archived)

    async def read(**args):
        arguments = {"path": "saved.txt", **args}
        call = ToolCall(id="reader", function=FunctionCall(name="ReadToolOutput", arguments=json.dumps(arguments)))
        return json.loads((await registry.dispatch(call)).content)

    async def check():
        first = (await read())["result"]
        assert first["content"] == payload[:4000] and first["next_offset"] == 4000
        assert first["next_line"] is None
        page = (await read(start=8190, length=10))["result"]
        assert page["content"] == payload[8190:8200] and page["next_offset"] == 8200
        line = (await read(start_line=2, end_line=2))["result"]
        assert line["content"] == "中\n" and line["next_line"] is None
        found = (await read(query="needle", case_sensitive=False, max_matches=1))["result"]
        assert found["matches"][0]["offset"] == 8191 and found["matches"][0]["line"] == 1
        more = (await read(query="needle", case_sensitive=False, start=found["next_offset"]))["result"]
        assert len(more["matches"]) == 1 and more["matches"][0]["line"] == 3
        assert more["next_offset"] is None
        assert (await read(path="../outside.txt"))["error"] == "invalid_path"
        assert (await read(path=str(workspace / "outside.txt")))["error"] == "path_outside_workspace"

    asyncio.run(check())


def http_response(content=None, calls=()):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [call.model_dump(mode="json") for call in calls]
    return httpx.Response(200, json={"id": "model-result", "model": "deepseek-flash", "choices": [
        {"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"},
    ]})


def large_tool(name, executions):
    async def run(_args):
        executions.append(name)
        return "字" * 52_000

    return Tool(ToolDefinition(function=FunctionDefinition(name=name, parameters={"type": "object"})),
                run, ToolAccess(Operation.PURE))


def test_cli_summary_audit_and_ephemeral_reader_cleanup(workspace, auth, monkeypatch, agent_project):
    provider_requests = []
    executed = []
    paths = []

    def registry(root, **kwargs):
        paths.append(kwargs["output_directory"])
        instance = create_tool_registry(root, **kwargs)
        instance.register(large_tool("large", executed))
        return instance

    def transport(request):
        data = json.loads(request.content)
        provider_requests.append(data)
        last = data["messages"][-1]
        if len(provider_requests) == 1:
            return http_response(calls=[ToolCall(id="large", function=FunctionCall(name="large", arguments="{}"))])
        if len(provider_requests) == 2:
            assert "tools" not in data and data["thinking"] == {"type": "disabled"}
            return http_response(content="独立摘要")
        if len(provider_requests) == 3:
            output = json.loads(last["content"])
            assert last["tool_call_id"] == "large" and output["summary"] == "独立摘要"
            args = json.dumps({"path": output["path"], "start": 0, "length": 80})
            return http_response(calls=[ToolCall(id="read", function=FunctionCall(name="ReadToolOutput", arguments=args))])
        assert "字" in json.loads(last["content"])["result"]["content"]
        return http_response(content="完成")

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(enabled=False)))
    monkeypatch.setattr(cli, "create_tool_registry", registry)
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(transport), **kwargs,
    ))
    runner = CliRunner()
    argv = ["agent", "读取输出", "--workspace", str(workspace), "--no-mcp", "--no-stream"]
    for persist in (False, True):
        provider_requests.clear()
        completed = runner.invoke(cli.app, argv if persist else [*argv, "--no-session"])
        assert completed.exit_code == 0, completed.exception
        assert completed.stdout == "完成\n" and len(provider_requests) == 4
        assert paths[-1].is_dir() is persist
    assert executed == ["large", "large"]
    directory = paths[-1].parent
    raw = list(storage.read_lines(directory / "transcript.jsonl"))
    original = next(row["message"]["content"] for row in raw if row["message"].get("tool_call_id") == "large")
    assert len(original) > 50_000 and "独立摘要" not in original
    events = list(storage.read_lines(directory / "events.jsonl"))
    assert [event["kind"] for event in events if "request" in event["kind"]] == [
        "request", "summary_request", "request", "request",
    ]
    assert json.loads((directory / "state.json").read_bytes())["model_steps"] == 3
    metrics = SessionManager(workspace, storage_project=agent_project).status(directory.name)["metrics"]
    assert metrics["output_archives"] == 1 and metrics["llm_attempts"] == 4


def test_archive_failure_stops_model_and_recovery_reuses_committed_result(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    executed = []
    requests = []

    def respond(http_request):
        payload = json.loads(http_request.content)
        requests.append(payload)
        if len(requests) == 1:
            return http_response(calls=[ToolCall(id="large", function=FunctionCall(name="large", arguments="{}"))])
        assert payload["messages"][-1]["tool_call_id"] == "large"
        assert json.loads(payload["messages"][-1]["content"])["archived"]
        return http_response(content="recovered")

    async def run(prompt):
        with manager.open(identifier, writable=True) as journal:
            registry = create_tool_registry(workspace, output_directory=journal.output_directory, session_output=True)
            registry.register(large_tool("large", executed))
            async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(respond)) as client:
                loop = AgentLoop(client, AgentSettings(), registry)
                return await loop.run_turn(prompt, state=TurnState(), stream=False, journal=journal)

    original_writer = storage.atomic_bytes

    def fail(path, data, **kwargs):
        if path.suffix == ".txt":
            raise OSError("injected disk failure")
        return original_writer(path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_bytes", fail)
        with pytest.raises(SessionError, match="工具输出"):
            asyncio.run(run("large"))
    assert len(requests) == 1 and executed == ["large"]
    with manager.open(identifier) as journal:
        assert len(journal.messages[-1].content) > 50_000 and journal.pending() == []
    assert asyncio.run(run(None)).message.content == "recovered"
    assert executed == ["large"]


def test_recovered_batch_combines_completed_and_pending_results(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    calls = [ToolCall(id=name, function=FunctionCall(name=name, arguments="{}")) for name in ("top", "middle", "last")]
    sizes = {"top": 49_000, "middle": 29_000, "last": 26_000}
    executions = []

    async def run(prompt):
        with manager.open(identifier, writable=True) as journal:
            registry = create_tool_registry(workspace, output_directory=journal.output_directory, session_output=True)
            for original in calls:
                name = original.function.name
                async def produce(_args, name=name):
                    executions.append(name)
                    return "x" * sizes[name]
                registry.register(Tool(ToolDefinition(function=FunctionDefinition(name=name)), produce, ToolAccess(Operation.PURE)))

            def provider(request):
                messages = json.loads(request.content)["messages"]
                if messages[-1]["role"] == "user":
                    return http_response(calls=calls)
                results = [message for message in messages if message["role"] == "tool"]
                assert [message["tool_call_id"] for message in results] == ["top", "middle", "last"]
                assert [json.loads(message["content"]).get("archived", False) for message in results] == [True, True, False]
                return http_response(content="restored")

            async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(provider)) as client:
                return await AgentLoop(client, AgentSettings(), registry).run_turn(
                    prompt, state=TurnState(), stream=False, journal=journal,
                )

    original_before = SessionJournal.before_tool

    def before(journal, call, *args):
        if call.id == "last":
            raise OSError("interrupt before the remaining call")
        original_before(journal, call, *args)

    with monkeypatch.context() as patch:
        patch.setattr(SessionJournal, "before_tool", before)
        with pytest.raises(SessionError):
            asyncio.run(run("all results"))
    assert executions == ["top", "middle"]
    assert asyncio.run(run(None)).message.content == "restored"
    assert executions == ["top", "middle", "last"]


def test_mcp_payload_is_archived_without_context_pretrim(workspace):
    from mcp.types import CallToolResult, TextContent

    from smooth_code.mcp.manager import _result_payload

    text = "内容" * 35_000
    result = CallToolResult(content=[TextContent(type="text", text=text)], structured_content={"value": text})
    payload = _result_payload(result, ())
    assert payload["text"] == text and payload["structured"]["value"] == text
    raw = ToolMessage(tool_call_id="mcp-result", content=json.dumps({"ok": True, "result": payload}, ensure_ascii=False))
    projected = json.loads(project(ToolOutputManager(workspace), [raw])[0].content)
    assert projected["archived"]
    assert (workspace / projected["path"]).read_bytes() == raw.content.encode("utf-8")

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import AgentSettings, LLMSettings, MemorySettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState
from smooth_code.llm.base import FunctionCall, FunctionDefinition, ToolCall, ToolDefinition, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.security.models import Operation, PermissionMode, ToolAccess
from smooth_code.sessions import storage
from smooth_code.sessions.journal import SessionJournal
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.base import Tool
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.utils.exceptions import SessionError, StepLimitError


@pytest.fixture
def manager(monkeypatch):
    with TemporaryDirectory(prefix="smooth-code-sessions-") as directory, monkeypatch.context() as patch:
        patch.chdir(directory)
        yield SessionManager(Path(directory))


def response(message, finish="stop"):
    return httpx.Response(200, json={"id": "reply", "model": "deepseek-flash", "choices": [
        {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish},
    ]})


def tool_call(identifier, name="change", **arguments):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def run_turn(manager, identifier, auth, respond, *, prompt=None, retry=None, skip=None, configure=None, settings=None,
             command_denylist=()):
    async def execute(journal):
        registry = create_tool_registry(manager.workspace, permission_mode=PermissionMode.TRUST,
                                        output_directory=journal.output_directory, session_output=True,
                                        command_denylist=command_denylist)
        if configure:
            configure(registry)
        async with AsyncDeepSeekClient(auth, LLMSettings(max_retries=0), transport=httpx.MockTransport(respond),
                                      record_attempt=journal.request_attempt) as client:
            loop = AgentLoop(client, settings if settings is not None else AgentSettings(), registry)
            return await loop.run_turn(prompt, state=TurnState(), stream=False, journal=journal,
                                       permission_mode=PermissionMode.TRUST, retry_tool=retry, skip_tool=skip)

    with manager.open(identifier, secret=auth.api_key.get_secret_value(), writable=True) as journal:
        return asyncio.run(execute(journal))


def test_resume_without_step_limit_continues_past_old_default(manager, auth, monkeypatch):
    identifier = manager.create()
    steps = iter(range(8))

    def request_tool(_):
        call = tool_call(f"step-{next(steps)}", "calculator", operation="add", a=1, b=2)
        return response({"tool_calls": [call]}, "tool_calls")

    with pytest.raises(StepLimitError):
        run_turn(manager, identifier, auth, request_tool, prompt="Calculate", settings=AgentSettings(max_steps=8))
    assert manager.status(identifier)["pending_tools"] == 1

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    result = CliRunner().invoke(cli.app, ["shell"], input=f"/use {identifier}\nContinue\n/exit\n")
    assert result.exit_code == 0, result.exception
    assert f"/resume {identifier}" in result.stderr

    def finish(request):
        assert json.loads(request.content)["messages"][-1]["tool_call_id"] == "step-7"
        return response({"content": "Done"})

    assert run_turn(manager, identifier, auth, finish).message.content == "Done"
    completed = manager.status(identifier)
    assert completed["status"] == "succeeded"
    assert completed["model_steps"] == 9


def test_default_cli_persists_retries_and_continues_session(manager, auth, monkeypatch, empty_skill_catalog):
    seen = []

    def respond(request):
        body = request.content
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(429)
        if len(seen) == 2:
            return response({"content": "first answer"})
        return response({"content": "second answer"})

    async def no_wait(_):
        pass

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(enabled=False)))
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(respond), sleep=no_wait, **kwargs,
    ))
    runner = CliRunner()
    workspace = ["--workspace", str(manager.workspace), "--no-mcp"]
    first = runner.invoke(cli.app, ["agent", "first question", "--system", "system text", "--no-stream", *workspace])
    assert first.exit_code == 0, first.exception
    identifier = re.search(r"session_[0-9a-f]{32}", first.stderr)[0]
    assert first.stdout == "first answer\n"
    follow = runner.invoke(cli.app, ["agent", "second question", "--session", identifier, "--no-stream", *workspace])
    assert follow.exit_code == 0, follow.exception
    assert follow.stdout == "second answer\n"
    assert [(item["role"], item["content"]) for item in json.loads(seen[-1])["messages"]] == [
        ("system", "system text"), ("user", "first question"), ("assistant", "first answer"), ("user", "second question"),
    ]
    directory = manager.root / identifier
    assert (directory / "summary.json").is_file()
    snapshots = sorted((directory / "requests").glob("request_*.json"))
    assert [path.read_bytes() for path in snapshots] == seen
    assert auth.api_key.get_secret_value().encode() not in b"".join(path.read_bytes() for path in snapshots)
    events = list(storage.read_lines(directory / "events.jsonl"))
    assert [(item["turn"], item["step"], item["attempt"]) for item in events if item["kind"] == "request"] == [
        (1, 1, 1), (1, 1, 2), (2, 1, 1),
    ]
    ephemeral = runner.invoke(cli.app, ["agent", "ephemeral", "--no-session", "--no-stream", *workspace])
    assert ephemeral.exit_code == 0, ephemeral.exception
    assert [row["id"] for row in manager.list()] == [identifier]


@pytest.mark.parametrize("interruption", ["before_start", "before_result", "after_result"])
def test_recovery_replays_only_when_safe(manager, auth, monkeypatch, interruption):
    identifier = manager.create()
    recorded_path = manager.workspace / "result.txt"
    executions = []
    sent = []

    def configure(registry):
        async def change(arguments):
            path = Path(arguments["path"])
            executions.append(path)
            path.write_text(str(len(executions)), encoding="utf-8")
            return {"writes": len(executions)}

        definition = ToolDefinition(function=FunctionDefinition(name="change", parameters={
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
        }))
        registry.register(Tool(definition, change, ToolAccess(Operation.WRITE, "path")))

    def respond(request):
        messages = json.loads(request.content)["messages"]
        sent.append(messages)
        if messages[-1]["role"] == "user":
            return response({"tool_calls": [tool_call("call-write", path="result.txt")]}, "tool_calls")
        return response({"content": "finished"})

    def stop(*_args, **_kwargs):
        raise OSError("injected disk failure")

    with monkeypatch.context() as patch:
        methods = {"before_start": "before_tool", "before_result": "result", "after_result": "_materialize"}
        method = methods[interruption]
        if method == "_materialize":
            original = SessionJournal._materialize

            def interrupt_after_commit(self, record):
                if executions:
                    stop()
                original(self, record)

            patch.setattr(SessionJournal, method, interrupt_after_commit)
        else:
            patch.setattr(SessionJournal, method, stop)
        with pytest.raises(SessionError, match="读.*写"):
            run_turn(manager, identifier, auth, respond, prompt="apply", configure=configure)

    assert len(sent) == 1
    assert len(executions) == (0 if interruption == "before_start" else 1)
    if interruption == "before_result":
        with pytest.raises(SessionError, match="call-write"):
            run_turn(manager, identifier, auth, respond, configure=configure)
        assert len(executions) == 1 and len(sent) == 1
        final = run_turn(manager, identifier, auth, respond, retry="call-write", configure=configure)
        assert len(executions) == 2
    else:
        final = run_turn(manager, identifier, auth, respond, configure=configure)
        assert len(executions) == 1
    assert final.message.content == "finished"
    assert recorded_path.is_file()
    assert [message["role"] for message in sent[-1]] == ["user", "assistant", "tool"]
    assert sent[-1][-1]["tool_call_id"] == "call-write"
    with manager.open(identifier) as journal:
        assert not journal.incomplete
        assert journal.accepted_steps == 2
        assert len(list(journal.output_directory.glob("tool_*.json"))) == 1


@pytest.mark.parametrize("tool", ["WriteFile", "DeleteFile"])
def test_skip_unknown_blocks_equivalent_file_change_with_new_id(manager, auth, monkeypatch, tool):
    identifier = manager.create()
    target = manager.workspace / "note.txt"
    options = {"content": "once"} if tool == "WriteFile" else {}
    repeated_options = (options | {"overwrite": False}) if tool == "WriteFile" else {}
    if tool == "DeleteFile":
        target.write_text("before", encoding="utf-8")

    def respond(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            return response({"tool_calls": [tool_call("original", tool, path="note.txt", **options)]}, "tool_calls")
        last = messages[-1]
        assert json.loads(last["content"])["error"] == "tool_outcome_unknown"
        if last["tool_call_id"] == "original":
            return response({"tool_calls": [tool_call("new-id", tool, path=str(target), **repeated_options)]}, "tool_calls")
        return response({"content": "outcome unknown"})

    with monkeypatch.context() as patch:
        def fail(*_args, **_kwargs):
            raise OSError
        patch.setattr(SessionJournal, "result", fail)
        with pytest.raises(SessionError):
            run_turn(manager, identifier, auth, respond, prompt="change the file")
    assert target.exists() is (tool == "WriteFile")
    with pytest.raises(SessionError, match="original"):
        run_turn(manager, identifier, auth, respond)
    result = run_turn(manager, identifier, auth, respond, skip="original")
    assert result.message.content == "outcome unknown"
    with manager.open(identifier) as journal:
        assert journal.started("original") is not None
        assert journal.started("new-id") is None


@pytest.mark.parametrize("resolution", ["skip", "retry"])
def test_unknown_command_is_not_replayed_and_retry_rechecks_policy(manager, auth, monkeypatch, resolution):
    identifier = manager.create()
    first = {"executable": "python", "args": ["-c", "print('first')"]}
    other = first | {"args": ["-c", "print('other')"]}
    launches = []

    async def launch(executable, args, cwd, timeout, *, env, output=None, secrets=()):
        launches.append(args)
        return {"exit_code": 0, "stdout": "ran"}

    monkeypatch.setattr("smooth_code.tools.commands._run_process", launch)

    def respond(request):
        last = json.loads(request.content)["messages"][-1]
        if last["role"] == "user":
            return response({"tool_calls": [tool_call("original", "RunCommand", **first)]}, "tool_calls")
        result = json.loads(last["content"])
        if last["tool_call_id"] == "original":
            assert result["error"] == "tool_outcome_unknown"
            return response({"tool_calls": [tool_call("same", "RunCommand", **first, timeout_seconds=5)]}, "tool_calls")
        elif last["tool_call_id"] == "same":
            assert result["error"] == "tool_outcome_unknown"
            return response({"tool_calls": [tool_call("other", "RunCommand", **other)]}, "tool_calls")
        else:
            assert last["tool_call_id"] == "other" and result["ok"]
        return response({"content": "done"})

    def interrupt(*_args, **_kwargs):
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(SessionJournal, "result", interrupt)
        with pytest.raises(SessionError):
            run_turn(manager, identifier, auth, respond, prompt="run the command")
    with pytest.raises(SessionError, match="original"):
        run_turn(manager, identifier, auth, respond)
    assert launches == [first["args"]]
    if resolution == "retry":
        with pytest.raises(SessionError, match="command_blocked"):
            run_turn(manager, identifier, auth, respond, retry="original", command_denylist=("python",))
        with manager.open(identifier) as journal:
            assert [call.id for call in journal.pending()] == ["original"]
        assert launches == [first["args"]]
        return
    result = run_turn(manager, identifier, auth, respond, skip="original")
    assert result.message.content == "done"
    assert launches == [first["args"], other["args"]]


def test_session_lock_visibility_export_delete_and_tool_isolation(manager):
    main = manager.create()
    other = manager.create()
    with manager.open(main, writable=True) as active:
        active.begin(UserMessage(content="private"), PermissionMode.DEFAULT, None)
        artifact = active.output_directory / "artifact.txt"
        artifact.write_text("own output", encoding="utf-8")
        with pytest.raises(SessionError, match="正在使用"):
            manager.delete(main)
        result = subprocess.run([sys.executable, "-c", "from smooth_code.cli import main; main()", "session", "show",
                                 main, "--workspace", str(manager.workspace)], capture_output=True, timeout=10)
        assert result.returncode == 1 and b"Traceback" not in result.stderr
        with manager.open(other, writable=True) as second:
            assert second.records == []
            registry = create_tool_registry(manager.workspace, output_directory=second.output_directory, session_output=True)
            def read(tool, path):
                call = ToolCall(id="access", function=FunctionCall(name=tool, arguments=json.dumps({"path": str(path)})))
                return json.loads(asyncio.run(registry.dispatch(call)).content)
            assert read("ReadFile", artifact)["error"] == "excluded_path"
            assert read("ReadToolOutput", artifact)["error"] == "path_outside_workspace"
            other_artifact = second.output_directory / "artifact.txt"
            other_artifact.write_text("other output", encoding="utf-8")
            assert read("ReadToolOutput", "artifact.txt")["result"]["content"] == "other output"

    runner = CliRunner()
    workspace = ["--workspace", str(manager.workspace)]
    result = runner.invoke(cli.app, ["session", "list", *workspace])
    assert main in result.stdout and other in result.stdout
    result = runner.invoke(cli.app, ["session", "show", main, *workspace])
    assert json.loads(result.stdout)["message"]["content"] == "private"
    out = manager.workspace / "export.jsonl"
    assert runner.invoke(cli.app, ["session", "export", main, "--output", str(out), *workspace]).exit_code == 0
    assert json.loads(out.read_bytes())["message"]["content"] == "private"
    assert runner.invoke(cli.app, ["session", "export", main, "--output", str(out), *workspace]).exit_code == 1
    assert runner.invoke(cli.app, ["session", "delete", main, *workspace], input="n\n").exit_code == 1
    assert runner.invoke(cli.app, ["session", "delete", main, "--yes", *workspace]).exit_code == 0
    assert [entry["id"] for entry in manager.list()] == [other]


def test_tail_repair_isolated_from_complete_corruption(manager):
    identifier = manager.create()
    with manager.open(identifier, writable=True) as journal:
        journal.begin(UserMessage(content="survives"), PermissionMode.DEFAULT, None)
    path = manager.root / identifier / "transcript.jsonl"
    complete = path.read_bytes()
    path.write_bytes(complete + b'{"seq"')
    with manager.open(identifier, writable=True) as journal:
        assert len(journal.records) == 1
    assert path.read_bytes() == complete
    corrupt = b"not-json\n" + complete
    path.write_bytes(corrupt)
    with pytest.raises(SessionError, match="损坏"):
        with manager.open(identifier, writable=True):
            pass
    assert path.read_bytes() == corrupt


def test_active_key_is_never_archived_and_snapshot_failure_stops_http(manager, auth, monkeypatch):
    identifier = manager.create()
    key = auth.api_key.get_secret_value()
    request_count = 0

    def respond(_request):
        nonlocal request_count
        request_count += 1
        return response({"content": "ordinary"})

    with pytest.raises(SessionError, match="API Key"):
        run_turn(manager, identifier, auth, respond, prompt=key)
    assert request_count == 0
    with manager.open(identifier) as journal:
        assert journal.records == []

    def fail_request(*_args):
        raise OSError
    monkeypatch.setattr(SessionJournal, "request_attempt", fail_request)
    with pytest.raises(SessionError):
        run_turn(manager, identifier, auth, respond, prompt="ordinary")
    assert request_count == 0
    for path in (manager.root / identifier).rglob("*"):
        if path.is_file():
            assert key.encode() not in path.read_bytes()


def test_recovery_automatically_replays_only_missing_read_in_batch(manager, auth, monkeypatch):
    identifier = manager.create()
    (manager.workspace / "one.txt").write_bytes(b"one")
    (manager.workspace / "two.txt").write_bytes(b"two")
    original_result = SessionJournal.result
    tool_ids = []

    def record(journal, message, **kwargs):
        tool_ids.append(message.tool_call_id)
        if message.tool_call_id == "two" and tool_ids.count("two") == 1:
            raise OSError("before second result")
        return original_result(journal, message, **kwargs)

    def respond(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            return response({"tool_calls": [tool_call("one", "ReadFile", path="one.txt"),
                                            tool_call("two", "ReadFile", path="two.txt")]}, "tool_calls")
        assert [(message["tool_call_id"], json.loads(message["content"])["result"]["content"])
                for message in messages if message["role"] == "tool"] == [("one", "one"), ("two", "two")]
        return response({"content": "both read"})

    monkeypatch.setattr(SessionJournal, "result", record)
    with pytest.raises(SessionError):
        run_turn(manager, identifier, auth, respond, prompt="read both")
    result = run_turn(manager, identifier, auth, respond)
    assert result.message.content == "both read"
    assert tool_ids == ["one", "two", "two"]


def test_recovery_reissues_interrupted_model_step_without_duplicate_user(manager, auth):
    identifier = manager.create()
    from smooth_code.utils.exceptions import APIError

    with pytest.raises(APIError):
        run_turn(manager, identifier, auth, lambda _: httpx.Response(503), prompt="first")

    def respond(request):
        assert json.loads(request.content)["messages"] == [{"role": "user", "content": "first"}]
        return response({"content": "done"})

    assert run_turn(manager, identifier, auth, respond).message.content == "done"
    with manager.open(identifier) as journal:
        assert len(journal.records) == 2 and journal.accepted_steps == 1
        assert [(event.step, event.attempt) for event in journal.events if event.kind == "request"] == [(1, 1), (1, 1)]


def test_output_from_provider_is_archived_with_active_key_redacted(manager, auth):
    identifier = manager.create()
    secret = auth.api_key.get_secret_value()
    result = run_turn(manager, identifier, auth, lambda _: response({"content": f"prefix {secret}"}), prompt="ordinary")
    assert result.message.content == "prefix [REDACTED]"
    for path in (manager.root / identifier).rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()


def test_abrupt_process_exit_releases_lock_and_keeps_committed_task(manager):
    identifier = manager.create()
    script = """
import os, sys
from pathlib import Path
from smooth_code.llm.base import UserMessage
from smooth_code.security.models import PermissionMode
from smooth_code.sessions.manager import SessionManager

with SessionManager(Path(sys.argv[1])).open(sys.argv[2], writable=True) as journal:
    journal.begin(UserMessage(content='committed'), PermissionMode.PLAN, None)
    os._exit(71)
"""
    child = subprocess.run([sys.executable, "-c", script, str(manager.workspace), identifier],
                           capture_output=True, timeout=10)
    assert child.returncode == 71, child.stderr
    with manager.open(identifier, writable=True) as restored:
        assert restored.incomplete
        assert restored.permission_mode is PermissionMode.PLAN
        assert restored.messages == [UserMessage(content="committed")]

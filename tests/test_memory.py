import asyncio
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import LLMSettings, MemorySettings, Settings
from smooth_code.llm.base import CompletionRequest, SystemMessage, UserMessage
from smooth_code.llm.tokens import RequestMeasure, TokenCounter, encode_payload
from smooth_code.memory import manager as memory_module
from smooth_code.memory.manager import MemoryManager
from smooth_code.memory.store import Entry, MemoryStore, Scope, Source
from smooth_code.sessions import storage
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.base import ToolInputError
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.exceptions import MemoryStoreError


@pytest.fixture
def homes(monkeypatch):
    with TemporaryDirectory(prefix="smooth-code-memory-tests-") as directory:
        root = Path(directory)
        projects = (root / "one" / "project", root / "two" / "project")
        for project in projects:
            project.mkdir(parents=True)
        agent_project = root / "agent"
        agent_project.mkdir()
        profile = root / "profile"
        with monkeypatch.context() as environment:
            environment.setenv("LOCALAPPDATA", str(profile))
            environment.setenv("XDG_CONFIG_HOME", str(profile))
            environment.chdir(agent_project)
            yield projects[0], projects[1], profile / "SmoothCode" / "data"


def _response(content=None, *, calls=None, finish_reason=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(200, json={"id": "reply", "model": "deepseek-flash", "choices": [{
        "index": 0, "message": message, "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
    }]})


def _update(*changes):
    return _response(json.dumps({"operations": changes}, ensure_ascii=False))


def _proposal(data, scope, quote, text=None, *, category=None, action="add", target=None, role="user"):
    source, = [key for key, row in data["current_turn"].items() if row["role"] == role]
    result = {"action": action, "scope": scope, "source_message_id": source, "evidence_quote": quote}
    if action != "delete":
        result |= {"category": category or ("preference" if scope == "user" else "project_knowledge"), "text": text}
    if target is not None:
        result["id"] = target
    return result


def _analysis(payload):
    return json.loads(payload["messages"][1]["content"]) if payload.get("response_format") else None


def _mock(monkeypatch, auth, respond, settings):
    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    original = cli.AsyncDeepSeekClient
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: original(
        auth, settings, transport=httpx.MockTransport(respond), **kwargs,
    ))


def _run(project, prompt, *args):
    return CliRunner().invoke(cli.app, ["agent", prompt, "--workspace", str(project),
                                        "--no-mcp", "--no-stream", *args])


def _session(result):
    identifier = re.search(r"session_[a-f0-9]{32}", result.stderr)[0]
    return Path.cwd() / "data" / "sessions" / identifier


def _names(payload):
    return {tool["function"]["name"] for tool in payload.get("tools", [])}


def test_memory_extracts_recalls_deduplicates_and_isolates_projects(homes, auth, monkeypatch, empty_skill_catalog):
    one, two, user_dir = homes
    first = "今后默认使用 uv。本项目遵循蓝色接口规范。"
    second = "另一个项目使用绿色接口规范。"
    legacy = MemoryStore(one / "data" / "project_memory", Scope.PROJECT)
    legacy_entry = Entry(
        id="mem_" + "a" * 32, category="project_knowledge", text="旧版项目记忆",
        source=Source(session_id="session_" + "a" * 32, message_id="message_1"),
    )
    assert legacy.commit(legacy.load(), (legacy_entry,))
    legacy_bytes = legacy.path.read_bytes()
    central = Path.cwd() / "data" / "project_memory"
    analyses = []
    task = first
    project = one
    settings = Settings()

    def provider(request):
        payload = json.loads(request.content)
        data = _analysis(payload)
        if data is not None:
            assert payload["stream"] is False and payload["thinking"] == {"type": "disabled"} and "tools" not in payload
            analyses.append(data)
            directory, = [
                d for d in (Path.cwd() / "data" / "sessions").glob("session_*")
                if task in (d / "transcript.jsonl").read_text(encoding="utf-8")
            ]
            assert storage.read_json(directory / "state.json")["status"] == "succeeded"
            if task == first:
                assert data["existing_memory"] == {"user": [], "project": []}
                return _update(_proposal(data, "user", "今后默认使用 uv", "默认使用 uv"),
                               _proposal(data, "project", "蓝色接口规范", "本项目遵循蓝色接口规范"))
            if task == second:
                assert data["existing_memory"]["project"] == []
                return _update(_proposal(data, "project", "绿色接口规范", "使用绿色接口规范"))
            assert data["existing_memory"]["project"][0]["text"] == "本项目遵循蓝色接口规范"
            return _update(_proposal(data, "project", "蓝色接口规范", " 本项目遵循蓝色接口规范 "))
        messages = payload["messages"]
        assert ("SearchMemory" in _names(payload)) is (task != "临时运行")
        if task == first:
            assert messages[0] == {"role": "system", "content": "原始系统提示"}
            return _response("首轮回复")
        if task == "临时运行":
            assert all("默认使用 uv" not in row["content"] for row in messages)
            return _response("临时任务完成")
        if task == second:
            return _response("第二个项目完成")
        assert "默认使用 uv" in messages[0]["content"]
        assert "蓝色接口规范" not in messages[0]["content"]
        if messages[-1]["role"] == "user":
            return _response(calls=[{"id": "search", "type": "function", "function": {
                "name": "SearchMemory", "arguments": '{"query":"蓝色接口规范"}',
            }}])
        entries = json.loads(messages[-1]["content"])["result"]["entries"]
        assert [entry["text"] for entry in entries] == (["本项目遵循蓝色接口规范"] if project == one else [])
        return _response("检索完成")

    _mock(monkeypatch, auth, provider, settings)
    original = _run(one, task, "--system", "原始系统提示")
    assert original.exit_code == 0, (original.exception, original.stderr)
    directory = _session(original)
    user = MemoryStore(user_dir, Scope.USER).load().entries[0]
    assert user.source.session_id == directory.name and user.source.message_id == "message_2"
    audit = list(storage.read_lines(directory / "events.jsonl"))
    memory_events = [row for row in audit if row["kind"] == "memory_update_request"]
    assert len(memory_events) == 1 and memory_events[0]["input_tokens"] > 0
    assert SessionManager(one, storage_project=Path.cwd()).status(directory.name)["metrics"]["memory_updates"] == 1
    assert [row["message"]["role"] for row in storage.read_lines(directory / "transcript.jsonl")] == [
        "system", "user", "assistant",
    ]
    project_file, = central.glob("*/memory.md")
    assert "蓝色接口规范" in project_file.read_text(encoding="utf-8")
    assert project_file.with_name(".gitignore").read_text() == "*\n"
    original_bytes = project_file.read_bytes()
    task = "本项目依然使用蓝色接口规范"
    duplicate = _run(one, task)
    assert duplicate.exit_code == 0, (duplicate.exception, duplicate.stderr)
    assert project_file.read_bytes() == original_bytes
    assert SessionManager(one, storage_project=Path.cwd()).status(_session(duplicate).name)["metrics"]["memory_updates"] == 0
    assert len(analyses) == 2

    project, task = two, "在另一个项目查询"
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(update_enabled=False)))
    separate = _run(two, task)
    assert separate.exit_code == 0, (separate.exception, separate.stderr)
    assert not (two / "data" / "project_memory").exists()
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    project, task = one, "先做计划"
    planned = _run(one, task, "--permission-mode", "plan")
    assert planned.exit_code == 0, (planned.exception, planned.stderr)
    task = "临时运行"
    ephemeral = _run(one, task, "--no-session")
    assert ephemeral.exit_code == 0, (ephemeral.exception, ephemeral.stderr)
    assert len(analyses) == 2

    task, project = second, two
    added = _run(two, task)
    assert added.exit_code == 0, (added.exception, added.stderr)
    assert len(list(central.glob("*/memory.md"))) == 2
    assert not (two / "data" / "project_memory").exists()

    runner = CliRunner()
    show = runner.invoke(cli.app, ["shell", "--workspace", str(one)], input="/memory\n/exit\n")
    assert show.exit_code == 0 and "蓝色接口规范" in show.output and "旧版项目记忆" not in show.output
    cleared = runner.invoke(cli.app, ["memory", "clear", "--scope", "project", "--workspace", str(one), "--yes"])
    assert cleared.exit_code == 0, cleared.exception
    show_one = runner.invoke(cli.app, ["memory", "show", "--scope", "project", "--workspace", str(one)])
    show_two = runner.invoke(cli.app, ["memory", "show", "--scope", "project", "--workspace", str(two)])
    assert show_one.exit_code == 0 and not show_one.output
    assert show_two.exit_code == 0 and "绿色接口规范" in show_two.output
    assert legacy.path.read_bytes() == legacy_bytes


def test_memory_updates_same_id_deletes_and_supports_offline_commands(homes, auth, monkeypatch):
    one, _, user_dir = homes
    correction = "今后默认使用 rye。本项目已取消蓝色接口规范。"

    def provider(request):
        payload = json.loads(request.content)
        data = _analysis(payload)
        if data is None:
            return _response("完成")
        user = data["existing_memory"]["user"]
        if not user:
            return _update(_proposal(data, "user", "今后默认使用 uv", "使用 uv"),
                           _proposal(data, "project", "蓝色接口规范", "蓝色接口规范"))
        return _update(
            _proposal(data, "user", "今后默认使用 rye", "使用 rye", action="update", target=user[0]["id"]),
            _proposal(data, "project", "已取消蓝色接口规范", action="delete",
                      target=data["existing_memory"]["project"][0]["id"]),
        )

    _mock(monkeypatch, auth, provider, Settings())
    response = _run(one, "今后默认使用 uv。本项目采用蓝色接口规范。")
    assert response.exit_code == 0, response.exception
    store = MemoryStore(user_dir, Scope.USER)
    identifier = store.load().entries[0].id
    response = _run(one, correction)
    assert response.exit_code == 0, response.exception
    entry, = store.load().entries
    assert entry.id == identifier and entry.text == "使用 rye"
    assert entry.source.session_id == _session(response).name
    assert MemoryManager(one, storage_project=Path.cwd()).show(Scope.PROJECT) == ()

    def unexpected_auth(_):
        raise AssertionError("offline memory commands must not load API authentication")

    monkeypatch.setattr(cli, "load_auth", unexpected_auth)
    runner = CliRunner()
    show = runner.invoke(cli.app, ["memory", "show", "--scope", "user"])
    assert show.exit_code == 0 and "使用 rye" in show.output and entry.source.session_id in show.output
    cancelled = runner.invoke(cli.app, ["memory", "clear", "--scope", "user"], input="n\n")
    assert cancelled.exit_code == 0 and len(store.load().entries) == 1
    cleared = runner.invoke(cli.app, ["memory", "clear", "--scope", "user", "--id", identifier, "--yes"])
    assert cleared.exit_code == 0 and not store.load().entries
    assert not runner.invoke(cli.app, ["memory", "show", "--scope", "user"]).output


@pytest.mark.parametrize("failure", [
    "credentials", "unverified", "inferred", "project_only", "invalid", "incomplete", "rate_limit", "timeout",
])
def test_memory_analysis_failures_preserve_success_and_skip_unsafe_updates(homes, auth, monkeypatch, failure):
    project, _, user_dir = homes
    credential = "password=do-not-store-this"
    calls = []
    monkeypatch.setattr(memory_module, "UPDATE_TIMEOUT_SECONDS", 0.1)

    async def provider(request):
        payload = json.loads(request.content)
        data = _analysis(payload)
        if data is None:
            return _response("已完成")
        calls.append(data)
        assert credential not in payload["messages"][1]["content"]
        assert "[REDACTED]" in payload["messages"][1]["content"]
        if failure == "timeout":
            await asyncio.sleep(10)
        if failure == "rate_limit":
            return httpx.Response(429)
        if failure == "invalid":
            return _response('{"operations": "invalid"}')
        if failure == "incomplete":
            return _response('{"operations": []}', finish_reason="content_filter")
        text = "api_key=generated-secret-value" if failure == "credentials" else "使用 uv"
        quote = {
            "unverified": "不存在的原话", "inferred": "这个项目使用 uv", "project_only": "始终使用 pip",
        }.get(failure, "今后默认使用 uv")
        return _update(_proposal(data, "user", quote, text))

    _mock(monkeypatch, auth, provider, Settings(llm=LLMSettings(max_retries=2)))
    result = _run(project, f"今后默认使用 uv。这个项目使用 uv。本项目始终使用 pip。\n{credential}")
    assert result.exit_code == 0 and result.stdout == "已完成\n"
    assert len(calls) == 1
    assert not (user_dir / "memory.md").exists()
    directory = _session(result)
    assert storage.read_json(directory / "state.json")["status"] == "succeeded"
    audit = [row for row in storage.read_lines(directory / "events.jsonl") if row["kind"] == "memory_update_request"]
    assert len(audit) == 1 and credential.encode() not in (directory / "requests" / audit[0]["file"]).read_bytes()


def test_memory_saves_verified_change_alongside_rejected_candidates(homes, auth, monkeypatch):
    project, _, user_dir = homes
    valid_quote = "本项目遵循蓝色接口规范"
    secret = "password=generated-value"

    def provider(request):
        data = _analysis(json.loads(request.content))
        if data is None:
            return _response("已完成")
        return _update(
            _proposal(data, "project", "模型改写过的证据", "不可保存"),
            _proposal(data, "project", valid_quote, secret),
            _proposal(data, "project", valid_quote, "无效目标", action="update", target="mem_" + "f" * 32),
            _proposal(data, "project", valid_quote, valid_quote),
        )

    _mock(monkeypatch, auth, provider, Settings())
    result = _run(project, valid_quote)
    assert result.exit_code == 0 and result.stdout == "已完成\n"
    assert "MemoryStoreError" not in result.stderr and secret not in result.stderr
    memory = MemoryManager(project, storage_project=Path.cwd())
    assert [entry.text for entry in memory.show(Scope.PROJECT)] == [valid_quote]
    assert not (user_dir / "memory.md").exists()


@pytest.mark.parametrize("configured_limit, expected_limit", [(None, 16384), (1024, 1024)])
def test_memory_analysis_output_limit(homes, auth, monkeypatch, configured_limit, expected_limit):
    project, _, _ = homes
    facts = [f"第 {index} 个模块遵循各自的蓝色接口规范。" for index in range(8)]
    reply = "\n".join(facts)
    limits = []

    def provider(request):
        payload = json.loads(request.content)
        data = _analysis(payload)
        if data is None:
            return _response(reply)
        limits.append(payload["max_tokens"])
        changes = [_proposal(data, "project", fact, fact, role="assistant") for fact in facts]
        if payload["max_tokens"] <= 1024:
            # Even a complete-looking subset must not be applied after truncation.
            partial = json.dumps({"operations": changes[:1]}, ensure_ascii=False)
            return _response(partial, finish_reason="length")
        return _update(*changes)

    _mock(monkeypatch, auth, provider, Settings(llm=LLMSettings(max_output_tokens=configured_limit)))
    result = _run(project, "检查项目接口规范")
    assert result.exit_code == 0 and result.stdout == reply + "\n"
    assert limits == [expected_limit]
    directory = _session(result)
    assert storage.read_json(directory / "state.json")["status"] == "succeeded"
    entries = MemoryManager(project, storage_project=Path.cwd()).show(Scope.PROJECT)
    if configured_limit is None:
        assert [entry.text for entry in entries] == facts[::-1]
        assert "reached the output limit" not in result.stderr
    else:
        assert entries == ()
        assert "Long-term memory analysis reached the output limit (1024 tokens)." in result.stderr


def test_memory_clear_invalidates_an_inflight_update(homes, auth, monkeypatch):
    project, _, user_dir = homes
    user = MemoryStore(user_dir, Scope.USER)

    def provider(request):
        data = _analysis(json.loads(request.content))
        if data is None:
            return _response("已完成")
        assert user.clear(None)
        return _update(_proposal(data, "user", "今后默认使用 uv", "使用 uv"),
                       _proposal(data, "project", "蓝色接口规范", "蓝色接口规范"))

    _mock(monkeypatch, auth, provider, Settings())
    result = _run(project, "今后默认使用 uv。本项目采用蓝色接口规范。")
    assert result.exit_code == 0, (result.exception, result.stderr)
    assert user.load().entries == ()
    memory = MemoryManager(project, storage_project=Path.cwd())
    assert [entry.text for entry in memory.show(Scope.PROJECT)] == ["蓝色接口规范"]


def test_memory_write_failure_preserves_previous_file_and_turn_success(homes, auth, monkeypatch):
    project, _, user_dir = homes
    store = MemoryStore(user_dir, Scope.USER)
    entry = Entry(id="mem_" + "d" * 32, category="preference", text="使用 uv",
                  source=Source(session_id="session_" + "a" * 32, message_id="message_1"))
    assert store.commit(store.load(), (entry,))
    before = store.path.read_bytes()
    original_write = storage.atomic_bytes

    def fail_memory(path, data, **options):
        if path == store.path:
            raise OSError("injected memory write failure")
        original_write(path, data, **options)

    def provider(request):
        data = _analysis(json.loads(request.content))
        if data is None:
            return _response("结果已保存")
        return _update(_proposal(data, "user", "今后默认使用 rye", "使用 rye", action="update", target=entry.id))

    monkeypatch.setattr(storage, "atomic_bytes", fail_memory)
    _mock(monkeypatch, auth, provider, Settings())
    result = _run(project, "今后默认使用 rye")
    assert result.exit_code == 0 and result.stdout == "结果已保存\n"
    assert store.path.read_bytes() == before
    assert storage.read_json(_session(result) / "state.json")["status"] == "succeeded"


def test_memory_store_rejects_linked_files_and_general_tools_block_access(homes):
    project, _, user_dir = homes
    store = MemoryStore(Path.cwd() / "data" / "project_memory" / "example-workspace", Scope.PROJECT)
    source = Source(session_id="session_" + "a" * 32, message_id="message_1")
    entry = Entry(id="mem_" + "b" * 32, category="project_knowledge", text="项目经验", source=source)
    assert store.commit(store.load(), (entry,))
    linked = project / "linked"
    os.link(store.path, linked)
    with pytest.raises(MemoryStoreError):
        store.load()
    with pytest.raises(MemoryStoreError):
        store.clear(None)
    linked.unlink()
    assert store.load().entries == (entry,)
    workspace = Workspace(project.parent.parent)
    for path in (store.path, user_dir / "memory.md"):
        with pytest.raises(ToolInputError, match="excluded_path"):
            workspace.path(str(path))


def test_recall_preserves_system_prompt_and_defers_to_input_budget():
    request = CompletionRequest(messages=[SystemMessage(content="original"), UserMessage(content="next")])
    counter = TokenCounter()

    def measure(candidate, _stream):
        body = encode_payload(candidate.model_dump(mode="json", exclude_none=True))
        return RequestMeasure(body, counter.count(body), input_budget=350)

    recall = ("偏好使用 uv", "其他偏好" * 80)
    result = MemoryManager.with_recall(request, recall, measure, stream=False)
    assert result.messages[0].content.startswith("original\n")
    assert "偏好使用 uv" in result.messages[0].content and "其他偏好" not in result.messages[0].content
    assert request.messages[0].content == "original"

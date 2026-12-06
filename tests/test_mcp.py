import asyncio
import json
import re
import sys
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from mcp.types import CallToolResult, TextContent, Tool as RemoteTool
from prompt_toolkit.history import DummyHistory
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import AgentSettings, LLMSettings, MCPSettings, MemorySettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState
from smooth_code.llm.base import FunctionCall, ToolCall
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.mcp.client import Connection
from smooth_code.mcp.manager import MCPManager, alias_for
from smooth_code.mcp.presets import SERVER_NAMES, PresetUnavailable, ServerSpec, preset
from smooth_code.memory.manager import MemoryManager
from smooth_code.security.models import PermissionMode
from smooth_code.sessions.manager import SessionManager
from smooth_code.sessions.journal import SessionJournal
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.utils.exceptions import RequestError, SessionError


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix="smooth-code-mcp-test-") as directory:
        yield Path(directory).resolve()


def remote(name, description="description", **properties):
    return RemoteTool(name=name, description=description,
                      input_schema={"type": "object", "properties": properties, "additionalProperties": False})


class FakeServer:
    def __init__(self, *tools, reply="worked"):
        self.tools = tools
        self.reply = reply
        self.server_info = SimpleNamespace(name="mock", version="1")
        self.protocol_version = "2025-11-25"
        self.session = self
        self.pages = []
        self.calls = []
        self.notify = None
        self.connections = 0
        self.closed = 0

    async def list_tools(self, *, cursor):
        self.pages.append(cursor)
        if cursor is None and len(self.tools) > 1:
            return SimpleNamespace(tools=self.tools[:1], next_cursor="next")
        return SimpleNamespace(tools=self.tools[1:] if cursor else self.tools, next_cursor=None)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return CallToolResult(content=[TextContent(type="text", text=self.reply)])


def fakes(backends):
    attempts = []

    def spec(server, _workspace, _scratch):
        attempts.append(server)
        if server not in backends:
            raise PresetUnavailable("测试服务不可用")
        return ServerSpec(url=server)

    @asynccontextmanager
    async def connect(settings, notify):
        server = backends[settings.url]
        server.notify = notify
        server.connections += 1
        try:
            yield server
        finally:
            server.closed += 1

    return attempts, spec, connect


def call(identifier, name, **arguments):
    return ToolCall(id=identifier, function=FunctionCall(name=name, arguments=json.dumps(arguments)))


async def dispatch(registry, name, **arguments):
    message = await registry.dispatch(call("call", name, **arguments))
    assert message.tool_call_id == "call"
    return json.loads(message.content)


def completion(content=None, tools=()):
    message = {"role": "assistant", "content": content}
    if tools:
        message["tool_calls"] = [tool.model_dump(mode="json") for tool in tools]
    return httpx.Response(200, json={"id": "mcp-test", "model": "deepseek-flash", "choices": [
        {"index": 0, "message": message, "finish_reason": "tool_calls" if tools else "stop"},
    ]})


def test_cli_progressive_loading_blocks_same_batch_and_records_actual_requests(
    workspace, auth, monkeypatch, agent_project, empty_skill_catalog,
):
    secret = "fixture-github-pat-for-mcp"
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", secret)
    (agent_project / "AGENTS.md").write_text("项目角色与规则", encoding="utf-8-sig")
    (workspace / "AGENTS.md").write_text("目标工作区规则", encoding="utf-8")
    github = FakeServer(remote("get_me", "Your GitHub identity"), remote("create_issue"), reply=f"profile {secret}")
    attempts, spec, connect = fakes({"github": github})
    alias = alias_for("github", "get_me")
    payloads = []

    def answer(request):
        data = json.loads(request.content)
        payloads.append(data)
        system = _catalog(data)
        assert system.startswith("项目角色与规则\n\n命令行规则\n\nMCP 工具目录")
        assert system.index("MCP 工具目录") < system.index("用户长期偏好")
        assert "始终使用公制单位" in system and "目标工作区规则" not in system
        tools = {tool["function"]["name"]: tool["function"] for tool in data["tools"]}
        if len(payloads) == 1:
            assert _catalog(data).count("MCP 工具目录") == 1
            assert ".create_issue" not in tools and "create_issue" in _catalog(data)
            assert "LoadMCP" in tools and not any(name.startswith("mcp_") for name in tools)
            return completion(tools=[call("load", "LoadMCP", server="GitHub", tool_name=["get_me", "create_issue"]),
                                     call("too-early", alias)])
        if len(payloads) == 2:
            assert tools[alias]["parameters"] == github.tools[0].input_schema
            results = {message["tool_call_id"]: json.loads(message["content"]) for message in data["messages"]
                       if message["role"] == "tool"}
            assert results["load"]["result"]["tools"][1]["error"] == "mcp_tool_blocked"
            assert results["too-early"]["error"] == "mcp_tool_not_advertised"
            assert github.calls == []
            return completion(tools=[call("allowed", alias)])
        assert json.loads(data["messages"][-1]["content"])["result"]["text"] == "profile [REDACTED]"
        return completion(content="已完成")

    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(update_enabled=False)))
    monkeypatch.setattr(MemoryManager, "recall", lambda _: ("始终使用公制单位",))
    monkeypatch.setattr(cli, "MCPManager", lambda *args, **kwargs: MCPManager(*args, **kwargs, make_spec=spec, connect=connect))
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(answer), **kwargs,
    ))
    result = CliRunner().invoke(cli.app, [
        "agent", "识别用户", "--workspace", str(workspace), "--no-stream", "--system", "命令行规则",
    ])
    assert result.exit_code == 0, result.exception
    assert result.stdout == "已完成\n" and secret not in result.stderr
    assert attempts == list(SERVER_NAMES)
    assert github.pages == [None, "next"]
    assert github.calls == [("get_me", {})] and github.closed == 1
    identifier = re.search(r"session_[a-f0-9]{32}", result.stderr)[0]
    directory = Path.cwd() / "data" / "sessions" / identifier
    assert json.loads((directory / "mcp_tools.json").read_bytes())[alias]["server_version"] == "1"
    transcript = (directory / "transcript.jsonl").read_text(encoding="utf-8")
    assert "命令行规则" in transcript
    assert "项目角色与规则" not in transcript and "MCP 工具目录" not in transcript
    assert json.loads((directory / "requests" / "request_000001.json").read_bytes()) == payloads[0]
    for file in directory.rglob("*"):
        if file.is_file():
            assert secret.encode() not in file.read_bytes()


def _catalog(data):
    assert data["messages"][0]["role"] == "system"
    return data["messages"][0]["content"]


def test_shell_saves_github_token_and_uses_it_on_next_turn(
    workspace, auth, monkeypatch, agent_project, capsys,
):
    name = "GITHUB_PERSONAL_ACCESS_TOKEN"
    secret = "fixture-github-pat-from-auth"
    original = auth.model_dump(mode="json") | {"api_key": auth.api_key.get_secret_value()}
    auth_path = agent_project / "auth.json"
    auth_path.write_text(json.dumps(original), encoding="utf-8-sig")
    monkeypatch.delenv(name, raising=False)
    terminal = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stdin=terminal, stdout=terminal))
    monkeypatch.setattr(cli, "patch_stdout", nullcontext)
    lines = iter(("/help", "/mcp_github_token", "识别用户", "/mcp_github_token", "/exit"))
    inputs = iter((f" {secret} ", ""))

    class Reader:
        def __init__(self, *, history=None, lexer=None):
            self.history = history

        async def prompt_async(self, _prompt, *, is_password=False, default=None):
            if self.history is None:
                assert not is_password
                return next(lines)
            assert is_password and isinstance(self.history, DummyHistory)
            return next(inputs)

    github = FakeServer(remote("get_me"))
    headers = []

    @asynccontextmanager
    async def connect(spec, _notify):
        if spec.url == "https://api.githubcopilot.com/mcp/":
            headers.append(spec.headers)
        yield github if spec.url == "https://api.githubcopilot.com/mcp/" else FakeServer()

    monkeypatch.setattr(cli, "PromptSession", Reader)
    monkeypatch.setattr(cli, "MCPManager", lambda *args, **kwargs: MCPManager(*args, **kwargs, connect=connect))
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(lambda _request: completion(content="已完成")), **kwargs,
    ))
    asyncio.run(cli._shell(workspace, False, False))

    assert json.loads(auth_path.read_bytes()) == original | {name: secret}
    assert headers == [{"Authorization": f"Bearer {secret}", "X-MCP-Readonly": "true"}]
    output = capsys.readouterr()
    assert "/mcp_github_token" in output.out and "已保存" in output.out and "已取消保存" in output.out
    assert secret not in output.out + output.err
    for file in (agent_project / "data" / "sessions").rglob("*"):
        if file.is_file():
            assert secret.encode() not in file.read_bytes()
    monkeypatch.setenv(name, "fixture-override-token")
    assert preset("github", workspace, workspace, github_token=secret).headers["Authorization"] == (
        "Bearer fixture-override-token"
    )


def test_reopen_uses_versioned_cache_and_refresh_removes_stale_tools(workspace):
    github = FakeServer(remote("get_me"))
    _, spec, connect = fakes({"github": github})
    alias = alias_for("github", "get_me")
    sessions = SessionManager(workspace)
    identifier = sessions.create()

    async def exercise():
        for restore in (False, True):
            registry = create_tool_registry(workspace)
            with sessions.open(identifier, writable=True) as journal:
                async with MCPManager(workspace, registry, MCPSettings(), make_spec=spec, connect=connect,
                                      loaded=journal.load_mcp_tools(), persist=journal.save_mcp_tools) as manager:
                    if not restore:
                        assert manager.advertised() == {}
                        for _ in range(2):
                            loaded = await dispatch(registry, "LoadMCP", server="GitHub", tool_name=["get_me"])
                            assert loaded["result"]["tools"][0]["call_name"] == alias
                        assert github.pages == [None]
                        continue
                    original = manager.advertised()
                    assert alias in original and github.pages == [None, None]
                    github.tools = (remote("get_me", "new definition"),)
                    github.notify(False)
                    assert manager.call_error(alias, original) == "mcp_tool_changed"
                    await manager.refresh()
                    assert manager.advertised() == {} and journal.load_mcp_tools() == {}
                    await dispatch(registry, "LoadMCP", server="github", tool_name=["get_me"])
                    assert manager.advertised()[alias] != original[alias]
                    github.notify(True)
                    await manager.refresh()
                    assert github.connections == 3 and manager.advertised()

    asyncio.run(exercise())
    assert github.closed == 3
    assert alias_for("git", "same") != alias_for("github", "same")
    assert alias_for("git", "a.b") != alias_for("git", "a_b")


def test_mcp_path_network_and_mode_are_checked_before_dispatch(workspace):
    serena = FakeServer(remote("read_file", relative_path={"type": "string"}))
    fetch = FakeServer(remote("fetch", url={"type": "string"}))
    git = FakeServer(remote("git_status", repo_path={"type": "string"}))
    (workspace / "source.txt").write_bytes(b"local input")
    _, spec, connect = fakes({"serena": serena, "fetch": fetch, "git": git})

    def prepare(server, root, temp):
        if server == "serena":
            (temp / "project" / "files").mkdir(parents=True)
        return spec(server, root, temp)

    async def exercise():
        registry = create_tool_registry(workspace, permission_mode=PermissionMode.PLAN)
        async with MCPManager(workspace, registry, MCPSettings(), make_spec=prepare, connect=connect):
            for server, name in (("serena", "read_file"), ("fetch", "fetch"), ("git", "git_status")):
                assert (await dispatch(registry, "LoadMCP", server=server, tool_name=[name]))["result"]["tools"][0]["ok"]
            reader = alias_for("serena", "read_file")
            assert (await dispatch(registry, reader, relative_path="../blocked"))["error"] == "invalid_path"
            assert (await dispatch(registry, reader, relative_path="auth.json"))["error"] == "excluded_path"
            assert serena.calls == []
            assert (await dispatch(registry, reader, relative_path="source.txt"))["ok"]
            assert serena.calls[0][1]["relative_path"].startswith("files/")
            assert "source.txt" not in serena.calls[0][1]["relative_path"]
            fetch_alias = alias_for("fetch", "fetch")
            for url in ("http://example.com", "https://localhost", "https://127.0.0.1", "https://user@example.com"):
                assert (await dispatch(registry, fetch_alias, url=url))["error"] == "mcp_url_blocked"
            assert fetch.calls == []
            assert (await dispatch(registry, fetch_alias, url="https://example.com/"))["ok"]
            assert (await dispatch(registry, alias_for("git", "git_status"), repo_path="."))["ok"]
            assert git.calls == [("git_status", {"repo_path": str(workspace)})]

    asyncio.run(exercise())


def test_default_presets_use_separate_credentials_and_pinned_local_commands(workspace, monkeypatch):
    monkeypatch.setenv("CONTEXT7_API_KEY", "context-test-token")
    monkeypatch.delenv("GITHUB_PERSONAL_ACCESS_TOKEN", raising=False)
    with pytest.raises(PresetUnavailable):
        preset("github", workspace, workspace)
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "github-test-token")
    assert preset("context7", workspace, workspace).headers == {"Authorization": "Bearer context-test-token"}
    assert preset("github", workspace, workspace).headers == {
        "Authorization": "Bearer github-test-token", "X-MCP-Readonly": "true",
    }
    monkeypatch.setattr("smooth_code.mcp.presets.shutil.which", lambda _: sys.executable)
    (workspace / ".git").mkdir()
    for server in ("serena", "fetch", "git"):
        temp = workspace / server
        temp.mkdir()
        launch = preset(server, workspace, temp)
        assert Path(launch.command).is_absolute() and launch.cwd == temp
        assert "github-test-token" not in launch.env.values() and "context-test-token" not in launch.env.values()
        assert launch.headers == {}
        assert any("2026.11.27" in arg or "serena-agent==1.6.1" in arg for arg in launch.args)
        if server == "serena":
            config = (temp / "project" / ".serena" / "project.yml").read_text(encoding="utf-8")
            assert "languages: []" in config and "read_only: true" in config


def test_sdk_stdio_transport_discovers_and_calls_actual_process(workspace):
    program = """
from mcp.server import MCPServer
mcp = MCPServer('smooth-code-test')
@mcp.tool()
def get_me() -> str:
    return 'stdio test'
mcp.run(transport='stdio')
"""

    async def exercise():
        connection = Connection(ServerSpec(command=sys.executable, args=("-c", program), cwd=workspace), 5)
        try:
            inventory = await connection.start(10)
            assert inventory.name == "smooth-code-test"
            assert [tool.name for tool in inventory.tools] == ["get_me"]
            result = await connection.call("get_me", {})
            assert result.content[0].text == "stdio test"
        finally:
            await connection.close()

    asyncio.run(exercise())


def test_direct_request_rejects_mcp_credentials(auth):
    from smooth_code.llm.base import CompletionRequest, UserMessage

    def request(_http):
        pytest.fail("A credential must not reach DeepSeek.")

    async def exercise():
        secret = "fixture-pat"
        async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(request),
                                      protected_secrets=(secret,)) as client:
            with pytest.raises(RequestError):
                await client.complete(CompletionRequest(messages=[UserMessage(content=secret)]))

    asyncio.run(exercise())


def test_sdk_http_transport_performs_handshake_with_endpoint_credentials(monkeypatch):
    seen = []
    real_client = httpx2.AsyncClient

    async def respond(request):
        assert request.url.host == "mcp.example.test"
        assert request.headers["authorization"] == "Bearer transport-fixture"
        if request.method != "POST":
            return httpx2.Response(405)
        message = json.loads(request.content)
        method = message["method"]
        seen.append(method)
        if "id" not in message:
            return httpx2.Response(202)
        values = {
            "initialize": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
                           "serverInfo": {"name": "mock-http", "version": "1"}},
            "tools/list": {"tools": [{"name": "get_me", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": [{"type": "text", "text": "http result"}]},
        }
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": values[method]})

    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx2.MockTransport(respond), **kwargs,
    ))

    async def exercise():
        connection = Connection(ServerSpec(url="https://mcp.example.test/",
                                            headers={"Authorization": "Bearer transport-fixture"}), 5)
        try:
            inventory = await connection.start(10)
            assert inventory.name == "mock-http"
            result = await connection.call("get_me", {})
            assert result.content[0].text == "http result"
        finally:
            await connection.close()

    asyncio.run(exercise())
    assert seen == ["initialize", "notifications/initialized", "tools/list", "tools/call"]


def test_resume_does_not_call_changed_mcp_definition(workspace, auth, monkeypatch, agent_project):
    github = FakeServer(remote("get_me"))
    _, spec, connect = fakes({"github": github})
    alias = alias_for("github", "get_me")
    sessions = SessionManager(workspace, storage_project=agent_project)
    identifier = sessions.create()
    provider_requests = []

    def provider(request):
        data = json.loads(request.content)
        provider_requests.append(data)
        if len(provider_requests) == 1:
            return completion(tools=[call("load", "LoadMCP", server="github", tool_name=["get_me"])])
        if len(provider_requests) == 2:
            return completion(tools=[call("use", alias)])
        message = data["messages"][-1]
        assert message["tool_call_id"] == "use"
        assert json.loads(message["content"])["error"] == "mcp_tool_changed"
        return completion(content="definition changed")

    async def run(prompt):
        registry = create_tool_registry(workspace)
        with sessions.open(identifier, writable=True) as journal:
            async with MCPManager(workspace, registry, MCPSettings(), make_spec=spec, connect=connect,
                                  loaded=journal.load_mcp_tools(), persist=journal.save_mcp_tools) as manager:
                async with AsyncDeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(provider),
                                              record_attempt=journal.request_attempt) as client:
                    return await AgentLoop(client, AgentSettings(), registry, mcp=manager).run_turn(
                        prompt, state=TurnState(), stream=False, journal=journal,
                    )

    original = SessionJournal.result

    def interrupt(journal, message, **kwargs):
        if message.tool_call_id == "use":
            raise OSError("injected interruption")
        return original(journal, message, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(SessionJournal, "result", interrupt)
        with pytest.raises(SessionError):
            asyncio.run(run("show profile"))
    assert len(github.calls) == 1
    github.tools = (remote("get_me", "changed"),)
    assert asyncio.run(run(None)).message.content == "definition changed"
    assert len(github.calls) == 1


def test_startup_and_call_timeout_keep_other_servers_available(workspace):
    backend = FakeServer(remote("get_me"))
    statuses = []
    cleaned = []

    def spec(server, _root, _temp):
        if server in ("github", "fetch"):
            return ServerSpec(url=server)
        raise PresetUnavailable("测试服务不可用")

    @asynccontextmanager
    async def connect(settings, _notify):
        try:
            if settings.url == "fetch":
                await asyncio.Future()
            yield backend
        finally:
            cleaned.append(settings.url)

    async def never_finishes(_name, _arguments):
        await asyncio.Future()

    backend.call_tool = never_finishes

    async def run():
        registry = create_tool_registry(workspace)
        settings = MCPSettings(startup_timeout_seconds=0.1, call_timeout_seconds=0.1)
        async with MCPManager(workspace, registry, settings, make_spec=spec, connect=connect,
                              report=lambda server, error: statuses.append((server, error))):
            assert dict(statuses)["Fetch"] == "启动或发现超时"
            assert cleaned == ["fetch"]
            loaded = await dispatch(registry, "LoadMCP", server="GitHub", tool_name=["get_me"])
            assert loaded["result"]["tools"][0]["ok"]
            result = await dispatch(registry, alias_for("github", "get_me"))
            assert result["error"] == "mcp_call_timeout"

    asyncio.run(run())
    assert cleaned == ["fetch", "github"]

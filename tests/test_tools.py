import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from smooth_code.llm.base import FunctionCall, FunctionDefinition, ToolCall, ToolDefinition
from smooth_code.tools.base import Tool
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.commands import OUTPUT_BYTES
from smooth_code.tools.registry import ToolRegistry
from smooth_code.utils.exceptions import AgentError


@pytest.fixture
def workspace_dir():
    with TemporaryDirectory(prefix="smooth-code-tools-") as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        yield workspace


async def dispatch(registry, name, **arguments):
    call = ToolCall(id=f"call-{name}", function=FunctionCall(name=name, arguments=json.dumps(arguments)))
    message = await registry.dispatch(call)
    assert message.tool_call_id == call.id
    return json.loads(message.content)


def invoke(registry, name, **arguments):
    return asyncio.run(dispatch(registry, name, **arguments))


def test_registry_validates_the_advertised_schema_and_keeps_it_stable():
    calls = []

    async def echo(values):
        calls.append(values)
        return values["word"]

    definition = ToolDefinition(function=FunctionDefinition(
        name="echo",
        description="Return the argument.",
        parameters={
            "type": "object",
            "properties": {"word": {"$ref": "#/$defs/word"}},
            "required": ["word"],
            "additionalProperties": False,
            "$defs": {"word": {"type": "string", "minLength": 2}},
        },
    ))
    tool = Tool(definition, echo)
    registry = ToolRegistry()
    assert invoke(registry, "echo", word="ok")["error"] == "unknown_tool"
    registry.register(tool)
    assert registry.get("echo").description == "Return the argument."
    assert registry.definitions() == [definition]
    with pytest.raises(AgentError, match="重复"):
        registry.register(tool)
    definition.function.parameters["required"] = []
    registry.definitions()[0].function.parameters.clear()
    registry.get("echo").definition.function.parameters.clear()
    assert invoke(registry, "echo")["error"] == "invalid_arguments"
    assert invoke(registry, "echo", word="x")["error"] == "invalid_arguments"
    assert invoke(registry, "echo", word="ok", extra=1)["error"] == "invalid_arguments"
    assert invoke(registry, "echo", word="ok") == {"ok": True, "result": "ok"}
    assert calls == [{"word": "ok"}]
    assert registry.unregister("echo") is True
    assert registry.unregister("echo") is False
    assert registry.get("echo") is None
    assert registry.definitions() == []


def test_registry_handles_invalid_schemas_and_handler_failures():
    async def fail(_values):
        raise RuntimeError("unexpected private exception")

    async def non_json(_values):
        return {"result": object()}

    def tool(name, handler, schema=None):
        return Tool(ToolDefinition(function=FunctionDefinition(name=name, parameters=schema)), handler)

    registry = ToolRegistry([tool("fail", fail), tool("non_json", non_json)])
    with pytest.raises(AgentError, match="Schema 无效"):
        registry.register(tool("invalid", fail, {"type": "unsupported"}))
    for name in ("fail", "non_json"):
        assert invoke(registry, name) == {"ok": False, "error": "tool_execution_failed"}
    assert invoke(registry, "fail", unknown="parameter")["error"] == "invalid_arguments"


def test_file_writes_edits_and_text_pages(workspace_dir):
    registry = create_tool_registry(workspace_dir)
    path = workspace_dir / "notes.txt"
    contents = "首行\r\nold\r\nend\r\n"
    assert invoke(registry, "WriteFile", path=path.name, content=contents)["ok"]
    assert path.read_bytes() == contents.encode()
    assert invoke(registry, "WriteFile", path=path.name, content="overwrite")["error"] == "already_exists"
    assert path.read_bytes() == contents.encode()
    page = invoke(registry, "ReadFile", path=path.name, max_lines=2)["result"]
    assert page == {"path": path.name, "start_line": 1, "end_line": 2, "content": "首行\r\nold\r\n", "next_line": 3}
    last = invoke(registry, "ReadFile", path=path.name, start_line=page["next_line"])["result"]
    assert last["content"] == "end\r\n"
    assert last["next_line"] is None

    assert invoke(registry, "EditFile", path=path.name, old_text="missing", new_text="x")["error"] == "text_not_found"
    assert path.read_bytes() == contents.encode()
    assert invoke(registry, "EditFile", path=path.name, old_text="old\nend", new_text="new\nline")["ok"]
    assert path.read_bytes() == "首行\r\nnew\r\nline\r\n".encode()
    assert invoke(registry, "WriteFile", path=path.name, content="aaaa", overwrite=True)["ok"]
    assert invoke(registry, "EditFile", path=path.name, old_text="aaa", new_text="x")["error"] == "ambiguous_match"
    assert path.read_text(encoding="utf-8") == "aaaa"
    assert list(workspace_dir.iterdir()) == [path]


def test_file_search_sorting_and_path_exclusions(workspace_dir):
    (workspace_dir / "a").mkdir()
    (workspace_dir / "a" / "match.txt").write_text("needle\nother\nNeedle", encoding="utf-8")
    (workspace_dir / "a.txt").write_text("Needle", encoding="utf-8")
    (workspace_dir / "b.bin").write_bytes(b"needle\x00binary")
    (workspace_dir / "auth.json").write_text("{\"test\":\"needle\"}", encoding="utf-8")
    (workspace_dir / ".git").mkdir()
    (workspace_dir / ".git" / "secret.txt").write_text("needle", encoding="utf-8")
    registry = create_tool_registry(workspace_dir)
    assert invoke(registry, "ListDirectory")["result"]["entries"] == [
        {"name": "a", "type": "directory"}, {"name": "a.txt", "type": "file"},
        {"name": "b.bin", "type": "file"},
    ]
    assert invoke(registry, "SearchFiles", pattern="**/*.txt")["result"] == {
        "files": ["a.txt", "a/match.txt"], "truncated": False,
    }
    assert invoke(registry, "SearchFiles", pattern="*.txt")["result"]["files"] == ["a.txt"]
    found = invoke(registry, "SearchText", query="needle", case_sensitive=False)["result"]["matches"]
    assert [(item["path"], item["line"]) for item in found] == [("a.txt", 1), ("a/match.txt", 1), ("a/match.txt", 3)]
    assert invoke(registry, "ReadFile", path="auth.json")["error"] == "excluded_path"
    assert invoke(registry, "SearchText", path="b.bin", query="needle")["error"] == "invalid_text_encoding"
    assert invoke(registry, "SearchFiles", pattern="../*")["error"] == "invalid_pattern"
    for invalid in ("../outside", "a/../a.txt", "C:foo", "a.txt:alternate", "a.txt.", "/outside"):
        assert invoke(registry, "ReadFile", path=invalid)["error"] == "invalid_path"


def test_search_marks_result_truncation(workspace_dir):
    (workspace_dir / "many.txt").write_text("match\n" * 101, encoding="utf-8")
    registry = create_tool_registry(workspace_dir)
    result = invoke(registry, "SearchText", query="match")["result"]
    assert len(result["matches"]) == 100
    assert result["truncated"] is True


def test_direct_and_recursive_paths_cannot_follow_external_links(workspace_dir):
    outside = workspace_dir.parent / "outside"
    outside.mkdir()
    (outside / "external.txt").write_text("outside", encoding="utf-8")
    link = workspace_dir / "alias"
    try:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory links are unavailable in this environment.")
    registry = create_tool_registry(workspace_dir)
    assert invoke(registry, "ReadFile", path="alias/external.txt")["error"] == "path_outside_workspace"
    assert invoke(registry, "SearchFiles", pattern="**/*.txt")["result"]["files"] == []
    assert invoke(registry, "WriteFile", path="alias/new.txt", content="blocked")["error"] == "path_outside_workspace"
    assert not (outside / "new.txt").exists()


def test_read_tool_output_uses_the_injected_directory(workspace_dir):
    output_directory = workspace_dir.parent / "artifacts"
    output_directory.mkdir()
    (workspace_dir / "answer.txt").write_text("workspace", encoding="utf-8")
    (output_directory / "answer.txt").write_bytes(b"output\nnext")
    registry = create_tool_registry(workspace_dir)
    assert invoke(registry, "ReadToolOutput", path="answer.txt")["error"] == "output_unavailable"
    registry = create_tool_registry(workspace_dir, output_directory=output_directory)
    output = invoke(registry, "ReadToolOutput", path="answer.txt", max_lines=1)["result"]
    assert output["content"] == "output\n"
    assert output["next_line"] == 2
    assert invoke(registry, "ReadToolOutput", path="missing.txt")["error"] == "not_found"
    assert invoke(registry, "ReadToolOutput", path="../workspace/answer.txt")["error"] == "invalid_path"


def test_local_command_argv_cwd_and_truncation(workspace_dir):
    registry = create_tool_registry(workspace_dir)
    (workspace_dir / "nested").mkdir()
    outcome = invoke(registry, "RunCommand", executable=sys.executable, cwd="nested", args=[
        "-c", "import json, os, sys; print(json.dumps([os.path.basename(os.getcwd()), sys.argv[1:]])); "
        "sys.stderr.write('x' * 70000)", "two words", "a & b", "", 'quotes"inside',
    ])
    assert outcome["ok"], outcome
    result = outcome["result"]
    assert json.loads(result["stdout"]) == ["nested", ["two words", "a & b", "", 'quotes"inside']]
    assert result["exit_code"] == 0
    assert result["stdout_truncated"] is False
    assert result["stderr_truncated"] is True
    assert len(result["stderr"]) == OUTPUT_BYTES


def test_local_command_failure_and_timeout(workspace_dir):
    registry = create_tool_registry(workspace_dir)
    result = invoke(registry, "RunCommand", executable=sys.executable, args=[
        "-c", "import sys; print('failed', file=sys.stderr); sys.exit(7)",
    ])
    assert result["error"] == "command_failed"
    assert result["result"]["exit_code"] == 7
    assert result["result"]["stderr"].strip() == "failed"
    timed_out = invoke(registry, "RunCommand", executable=sys.executable, timeout_seconds=0.2,
                       args=["-c", "import time; time.sleep(30)"])
    assert timed_out["error"] == "command_timeout"
    assert timed_out["result"]["exit_code"] is not None


def test_cancelled_command_closes_the_process_transport(workspace_dir, monkeypatch):
    from smooth_code.tools import commands

    async def run():
        started = asyncio.Event()
        children = []
        original = commands._CommandOutput.connection_made

        def remember(self, transport):
            original(self, transport)
            children.append(transport)
            started.set()

        monkeypatch.setattr(commands._CommandOutput, "connection_made", remember)
        registry = create_tool_registry(workspace_dir)
        task = asyncio.create_task(dispatch(registry, "RunCommand", executable=sys.executable,
                                            args=["-c", "import time; time.sleep(30)"]))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert children[0].get_returncode() is not None
        assert children[0].is_closing()

    asyncio.run(run())

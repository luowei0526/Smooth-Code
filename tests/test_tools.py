import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from smooth_code.llm.base import FunctionCall, FunctionDefinition, ToolCall, ToolDefinition
from smooth_code.security.models import Approval, Operation, PermissionMode, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.commands import OUTPUT_BYTES, _run_process
from smooth_code.tools.registry import ToolRegistry
from smooth_code.utils.exceptions import AgentError


@pytest.fixture
def workspace_dir():
    with TemporaryDirectory(prefix="smooth-code-tools-") as directory:
        workspace = Path(directory).resolve() / "workspace"
        workspace.mkdir()
        yield workspace


async def dispatch(registry, name, **arguments):
    call = ToolCall(id=f"call-{name}", function=FunctionCall(name=name, arguments=json.dumps(arguments)))
    message = await registry.dispatch(call)
    assert message.tool_call_id == call.id
    return json.loads(message.content)


def invoke(registry, name, **arguments):
    return asyncio.run(dispatch(registry, name, **arguments))


def test_package_version_reads_selected_metadata_without_importing(workspace_dir, monkeypatch):
    from smooth_code.tools import python_packages

    current = workspace_dir.parent / "current-site"
    workspace_site = workspace_dir / ".venv" / "Lib" / "site-packages"
    for site, version in ((current, "8.2.1"), (workspace_site, "9.1.0")):
        metadata = site / f"sample_package-{version}.dist-info" / "METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f"Name: sample-package\nVersion: {version}\n\n", encoding="utf-8")
        (site / "sample_package.py").write_text("raise RuntimeError('must not import')", encoding="utf-8")
    monkeypatch.syspath_prepend(str(current))
    monkeypatch.setattr(python_packages.sysconfig, "get_paths", lambda: {
        "purelib": str(current), "platlib": str(current),
    })
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.PLAN)
    assert invoke(registry, "GetPythonPackageVersion", package="Sample.Package")["result"] == {
        "package": "sample-package", "version": "8.2.1", "environment": "current",
    }
    assert invoke(registry, "GetPythonPackageVersion", package="sample-package", environment="workspace")["result"] == {
        "package": "sample-package", "version": "9.1.0", "environment": "workspace",
    }
    assert invoke(registry, "GetPythonPackageVersion", package="missing")["error"] == "python_package_not_found"
    assert invoke(registry, "GetPythonPackageVersion", package="../auth.json")["error"] == "invalid_arguments"
    assert invoke(registry, "ReadFile", path=".venv/Lib/site-packages/sample_package.py")["error"] == "excluded_path"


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
    tool = Tool(definition, echo, ToolAccess(Operation.PURE))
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
        return Tool(ToolDefinition(function=FunctionDefinition(name=name, parameters=schema)),
                    handler, ToolAccess(Operation.PURE))

    registry = ToolRegistry([tool("fail", fail), tool("non_json", non_json)])
    with pytest.raises(AgentError, match="Schema 无效"):
        registry.register(tool("invalid", fail, {"type": "unsupported"}))
    for name in ("fail", "non_json"):
        assert invoke(registry, name) == {"ok": False, "error": "tool_execution_failed"}
    assert invoke(registry, "fail", unknown="parameter")["error"] == "invalid_arguments"


def test_file_writes_edits_and_text_pages(workspace_dir):
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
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
    for invalid in ("../outside", "a/../a.txt", "C:foo", "a.txt:alternate", "a.txt."):
        assert invoke(registry, "ReadFile", path=invalid)["error"] == "invalid_path"


def test_search_marks_result_truncation(workspace_dir):
    (workspace_dir / "many.txt").write_text("match\n" * 101, encoding="utf-8")
    registry = create_tool_registry(workspace_dir)
    result = invoke(registry, "SearchText", query="match")["result"]
    assert len(result["matches"]) == 100
    assert result["truncated"] is True


@pytest.mark.parametrize("backend", ["rg", "python"])
def test_search_filters_context_and_pagination(workspace_dir, monkeypatch, backend):
    from smooth_code.tools import search

    if backend == "python":
        monkeypatch.setattr(search, "find_rg", lambda: None)
    elif search.find_rg() is None:
        pytest.skip("ripgrep unavailable")
    (workspace_dir / ".gitignore").write_text("ignored.py\nsub/*.py\n!sub/keep.py\n", encoding="utf-8")
    (workspace_dir / "sub").mkdir()
    for name in ("a.py", "b.py", "ignored.py", ".hidden.py", "sub/ignored.py", "sub/keep.py"):
        (workspace_dir / name).write_text("before\nneedle42\nafter\nneedle43\n", encoding="utf-8")
    registry = create_tool_registry(workspace_dir)
    query = {"query": r"needle\d+", "regex": True, "include": ["**/*.py"], "exclude": ["b.py"], "context": 1, "limit": 1}
    first = invoke(registry, "SearchText", **query)["result"]
    assert first["matches"][0]["context"] == [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}]
    rows = list(first["matches"])
    while first["truncated"]:
        first = invoke(registry, "SearchText", **query, cursor=first["next_cursor"])["result"]
        rows.extend(first["matches"])
    assert [(row["path"], row["line"]) for row in rows] == [
        ("a.py", 2), ("a.py", 4), ("sub/keep.py", 2), ("sub/keep.py", 4),
    ]
    page = invoke(registry, "SearchFiles", pattern="**/*.py", limit=1)["result"]
    assert page["files"] == ["a.py"]
    assert invoke(registry, "SearchFiles", pattern="**/*.py", cursor=page["next_cursor"])["result"]["files"] == [
        "b.py", "sub/keep.py",
    ]
    assert invoke(registry, "SearchFiles", pattern="*", limit=1, cursor=page["next_cursor"])["error"] == "invalid_cursor"
    files = invoke(registry, "SearchFiles", pattern="**/*.py", include_hidden=True, include_ignored=True)["result"]["files"]
    assert ".hidden.py" in files and "ignored.py" in files
    assert invoke(registry, "SearchText", query="(", regex=True)["error"] == "invalid_regex"


@pytest.mark.parametrize("backend", ["rg", "python"])
def test_external_search_confines_scope_and_returns_reusable_paths(workspace_dir, monkeypatch, backend):
    from smooth_code.tools import search

    if backend == "python":
        monkeypatch.setattr(search, "find_rg", lambda: None)
    elif search.find_rg() is None:
        pytest.skip("ripgrep unavailable")
    outside = workspace_dir.parent / "outside"
    outside.mkdir()
    (outside / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    for name in ("a.txt", "b.txt", "auth.json", "ignored.txt"):
        (outside / name).write_text("before\nneedle\nafter\nneedle\n", encoding="utf-8")
    (outside.parent / "sibling.txt").write_text("needle\n", encoding="utf-8")
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
    listing = invoke(registry, "ListDirectory", path=str(outside))["result"]
    assert listing["path"] == outside.as_posix()
    assert {entry["name"] for entry in listing["entries"]} == {".gitignore", "a.txt", "b.txt", "ignored.txt"}
    files = invoke(registry, "SearchFiles", path=str(outside), pattern="*.txt")["result"]["files"]
    assert files == [(outside / name).as_posix() for name in ("a.txt", "b.txt")]
    query = {"path": str(outside), "query": "needle", "context": 1, "limit": 1}
    rows = []
    page = invoke(registry, "SearchText", **query)["result"]
    for _ in range(4):
        rows.extend(page["matches"])
        if not page["truncated"]:
            break
        page = invoke(registry, "SearchText", **query, cursor=page["next_cursor"])["result"]
    assert not page["truncated"]
    assert [(row["path"], row["line"]) for row in rows] == [(path, line) for path in files for line in (2, 4)]
    assert rows[0]["context"] == [{"line": 1, "text": "before"}, {"line": 3, "text": "after"}]
    assert invoke(registry, "ReadFile", path=rows[0]["path"])["ok"]


def test_read_only_git_tools_in_plan_mode(workspace_dir):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git unavailable")

    def run(*args):
        subprocess.run([git, *args], cwd=workspace_dir, check=True, capture_output=True)

    run("init")
    (workspace_dir / "a.txt").write_text("staged\n", encoding="utf-8")
    run("add", "a.txt")
    (workspace_dir / "a.txt").write_text("unstaged\n", encoding="utf-8")
    (workspace_dir / "private.txt").write_text("private\n", encoding="utf-8")
    (workspace_dir / "auth.json").write_text("sensitive\n", encoding="utf-8")
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.PLAN)
    result = invoke(registry, "GitStatus")["result"]
    assert result["staged"] == [{"path": "a.txt", "status": "A"}]
    assert result["unstaged"] == [{"path": "a.txt", "status": "M"}]
    assert result["untracked"] == ["private.txt"]
    assert "+staged" in invoke(registry, "GitDiff", scope="staged")["result"]["diff"]
    assert "+unstaged" in invoke(registry, "GitDiff", path="a.txt")["result"]["diff"]
    assert invoke(registry, "GitDiff", path="auth.json")["error"] == "excluded_path"

    separate = workspace_dir.parent / "separate"
    separate.mkdir()
    seen = []

    async def confirm(request):
        seen.append(request.target)
        return Approval.ONCE

    registry = create_tool_registry(separate, permission_mode=PermissionMode.PLAN, confirm=confirm)
    target = workspace_dir / "a.txt"
    status = invoke(registry, "GitStatus", path=str(target))["result"]
    assert status["unstaged"] == [{"path": target.as_posix(), "status": "M"}]
    assert status["untracked"] == []
    assert "+unstaged" in invoke(registry, "GitDiff", path=str(target))["result"]["diff"]
    assert seen == [target, target]


def test_batch_edits_validate_original_ranges_and_preserve_crlf(workspace_dir):
    source = workspace_dir / "code.txt"
    source.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
    batch = [{"old_text": "alpha", "new_text": "new\nalpha"}, {"old_text": "gamma", "new_text": "delta"}]
    first = invoke(registry, "EditFile", path=source.name, edits=[*batch, {"old_text": "missing", "new_text": ""}])
    assert first["error"] == "text_not_found" and first["result"]["edit"] == 3
    overlap = invoke(registry, "EditFile", path=source.name, edits=[batch[0], {"old_text": "alpha\nbeta", "new_text": ""}])
    assert overlap["error"] == "overlapping_edits"
    assert source.read_bytes() == b"alpha\r\nbeta\r\ngamma\r\n"
    assert invoke(registry, "EditFile", path=source.name, edits=batch)["result"]["replacements"] == 2
    assert source.read_bytes() == b"new\r\nalpha\r\nbeta\r\ndelta\r\n"


def test_python_navigation_uses_static_src_layout(workspace_dir):
    (workspace_dir / "src").mkdir()
    (workspace_dir / "src" / "module.py").write_text("def helper():\n    return 1\nraise RuntimeError()\n", encoding="utf-8")
    (workspace_dir / "main.py").write_text("from module import helper\nhelper()\n", encoding="utf-8")
    (workspace_dir / "broken.py").write_text("def broken(\n", encoding="utf-8")
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.PLAN)
    result = invoke(registry, "FindDefinition", path="main.py", line=2, column=2)
    assert result["result"]["locations"] == [{"path": "src/module.py", "line": 1, "column": 5, "name": "helper"}]
    result = invoke(registry, "FindReferences", path="src/module.py", line=1, column=5)
    assert any((item["path"], item["line"]) == ("main.py", 2) for item in result["result"]["locations"])
    errors = invoke(registry, "GetDiagnostics", path="broken.py")["result"]["diagnostics"]
    assert errors and errors[0]["path"] == "broken.py"
    assert invoke(registry, "FindDefinition", path="main.py", line=99, column=2)["error"] == "invalid_position"


def test_external_python_navigation_uses_only_selected_source(workspace_dir):
    outside = workspace_dir.parent / "outside"
    outside.mkdir()
    target = outside / "main.py"
    target.write_text("from sibling import helper\nhelper()\nvalue = 1\nprint(value)\n", encoding="utf-8")
    (outside / "sibling.py").write_text("def helper(): pass\n", encoding="utf-8")
    broken = outside / "broken.py"
    broken.write_text("def broken(\n", encoding="utf-8")
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
    result = invoke(registry, "FindDefinition", path=str(target), line=2, column=2)
    assert result["result"]["locations"] == []
    result = invoke(registry, "FindDefinition", path=str(target), line=4, column=8)
    assert result["result"]["locations"] == [{"path": target.as_posix(), "line": 3, "column": 1, "name": "value"}]
    result = invoke(registry, "FindReferences", path=str(target), line=3, column=1)
    assert any(item["path"] == target.as_posix() and item["line"] == 4 for item in result["result"]["locations"])
    errors = invoke(registry, "GetDiagnostics", path=str(broken))["result"]["diagnostics"]
    assert errors and errors[0]["path"] == broken.as_posix()


def test_command_archive_keeps_tail_and_redacts(workspace_dir):
    output = workspace_dir.parent / "output"
    output.mkdir()
    secret = "secret-test-only-value"
    registry = create_tool_registry(workspace_dir, output_directory=output, permission_mode=PermissionMode.TRUST,
                                    secrets=(secret,))
    script = f"print('x' * (4*1024*1024 + 4096)); print('{secret} last-line')"
    result = invoke(registry, "RunCommand", executable="python", args=["-c", script])["result"]
    assert result["stdout_archive_truncated"] and "last-line" in result["stdout"]
    path = output / result["stdout_path"]
    assert path.stat().st_size <= 4 * 1024 * 1024
    assert secret not in path.read_text(encoding="utf-8")
    tail = invoke(registry, "ReadToolOutput", path=path.name, query="last-line")["result"]
    assert tail["matches"]


@pytest.mark.parametrize("executable", ["rm", "powershell", "cmd"])
def test_recursive_delete_protects_workspace_ancestors(workspace_dir, monkeypatch, executable):
    async def must_not_launch(*args, **kwargs):
        raise AssertionError("destructive command reached execution")

    monkeypatch.setattr("smooth_code.tools.commands._run_process", must_not_launch)
    target = str(workspace_dir.parent)
    args = {"rm": ["-r", target], "powershell": ["-Command", f'Remove-Item -LiteralPath "{target}" -Recurse'],
            "cmd": ["/c", f'rd /s "{target}"']}[executable]
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
    result = invoke(registry, "RunCommand", executable=executable, args=args)
    assert result == {"ok": False, "error": "command_blocked", "result": "此命令在黑名单中，不允许执行！"}


def test_batch_edit_detects_concurrent_change_before_replacing(workspace_dir, monkeypatch):
    from smooth_code.tools.workspace import Workspace

    source = workspace_dir / "code.txt"
    source.write_text("original", encoding="utf-8")
    original = Workspace.snapshot
    snapshots = 0

    def change_on_recheck(workspace, target):
        nonlocal snapshots
        snapshots += 1
        if snapshots == 2:
            target.write_text("changed by user", encoding="utf-8")
        return original(workspace, target)

    monkeypatch.setattr(Workspace, "snapshot", change_on_recheck)
    registry = create_tool_registry(workspace_dir, permission_mode=PermissionMode.TRUST)
    result = invoke(registry, "EditFile", path=source.name, edits=[{"old_text": "original", "new_text": "agent"}])
    assert result["error"] == "edit_target_changed"
    assert source.read_text(encoding="utf-8") == "changed by user"


def test_timeout_cleans_descendant_after_parent_exits(workspace_dir):
    marker = workspace_dir / "descendant-ran"
    wait_and_write = "import time,pathlib; time.sleep(2); pathlib.Path('descendant-ran').touch()"
    spawn = ("import subprocess,sys; subprocess.Popen([sys.executable, '-c', sys.argv[1]]); "
             "print('spawned', flush=True)")

    async def run():
        with pytest.raises(ToolInputError, match="command_timeout") as stopped:
            await _run_process(sys.executable, ["-c", spawn, wait_and_write], workspace_dir, 0.7)
        assert "spawned" in stopped.value.result["stdout"]
        await asyncio.sleep(2)
        assert not marker.exists()

    asyncio.run(run())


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
    assert invoke(registry, "DeleteFile", path="alias/external.txt")["error"] == "path_outside_workspace"
    assert (outside / "external.txt").is_file()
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
    assert invoke(registry, "ReadFile", path=str(output_directory / "answer.txt"))["error"] == "excluded_path"
    assert invoke(registry, "ReadToolOutput", path=str(workspace_dir / "answer.txt"))["error"] == "path_outside_workspace"


def test_local_command_argv_cwd_and_truncation(workspace_dir):
    (workspace_dir / "nested").mkdir()
    result = asyncio.run(_run_process(sys.executable, [
        "-c", "import json, os, sys; print(json.dumps([os.path.basename(os.getcwd()), sys.argv[1:]])); "
        "sys.stderr.write('x' * 70000)", "two words", "a & b", "", 'quotes"inside',
    ], workspace_dir / "nested", 10))
    assert json.loads(result["stdout"]) == ["nested", ["two words", "a & b", "", 'quotes"inside']]
    assert result["exit_code"] == 0
    assert result["stdout_truncated"] is False
    assert result["stderr_truncated"] is True
    assert len(result["stderr"]) == OUTPUT_BYTES


def test_local_command_failure_and_timeout(workspace_dir):
    with pytest.raises(ToolInputError, match="command_failed") as failed:
        asyncio.run(_run_process(sys.executable, ["-c", "import sys; print('failed', file=sys.stderr); sys.exit(7)"],
                                 workspace_dir, 10))
    assert failed.value.result["exit_code"] == 7
    assert failed.value.result["stderr"].strip() == "failed"
    with pytest.raises(ToolInputError, match="command_timeout") as timed_out:
        asyncio.run(_run_process(sys.executable, ["-c", "import time; time.sleep(30)"], workspace_dir, 0.2))
    assert timed_out.value.result["exit_code"] is not None


def test_cancelled_command_closes_the_process_transport(workspace_dir, monkeypatch):
    async def run():
        started = asyncio.Event()
        children = []
        original = asyncio.create_subprocess_exec

        async def remember(*args, **kwargs):
            process = await original(*args, **kwargs)
            children.append(process)
            started.set()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", remember)
        task = asyncio.create_task(_run_process(sys.executable, ["-c", "import time; time.sleep(30)"],
                                                workspace_dir, 10))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert children[0].returncode is not None

    asyncio.run(run())

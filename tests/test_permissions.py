import asyncio
import io
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from rich.console import Console

from smooth_code.config import Settings
from smooth_code.llm.base import FunctionCall, FunctionDefinition, ToolCall, ToolDefinition
from smooth_code.security.confirmation import TerminalConfirmation
from smooth_code.security.models import Approval, ApprovalRequest, Operation, PermissionMode, ToolAccess
from smooth_code.security.rules import RuleStore
from smooth_code.tools.base import Tool
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.registry import ToolRegistry


@pytest.fixture
def local_policy():
    with TemporaryDirectory(prefix="smooth-code-permissions-") as directory:
        root = Path(directory).resolve() / "workspace"
        root.mkdir()
        rules = RuleStore(root / "protected-rules")
        yield root, rules


async def invoke(registry, name, **arguments):
    call = ToolCall(id="permission_test", function=FunctionCall(name=name, arguments=json.dumps(arguments)))
    result = await registry.dispatch(call)
    assert result.tool_call_id == call.id
    return json.loads(result.content)


def apply(registry, name, **arguments):
    return asyncio.run(invoke(registry, name, **arguments))


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_modes_and_unconditional_command_and_path_denial(local_policy, mode, monkeypatch):
    from smooth_code.tools import commands

    root, rules = local_policy
    (root / "note.txt").write_bytes(b"before")
    (root / "auth.json").write_bytes(b"unapproved")
    launches = []

    async def fake_run(executable, argv, cwd, timeout, *, env):
        launches.append((executable, argv, cwd, env))
        return {"stdout": "Python 3.12", "exit_code": 0}

    monkeypatch.setattr(commands, "_run_process", fake_run)
    settings = Settings.model_validate({"permissions": {"command_denylist": ["BlockedTool.EXE"]}})
    registry = create_tool_registry(root, permission_mode=mode, rule_store=rules,
                                    command_denylist=settings.permissions.command_denylist)
    assert apply(registry, "ReadFile", path=str(root / "note.txt"))["result"]["content"] == "before"
    assert apply(registry, "ReadFile", path="../outside.txt")["error"] == "invalid_path"
    assert apply(registry, "ReadFile", path="auth.json")["error"] == "excluded_path"
    for name in ("Shutdown.EXE", "mkfs.ext4", "blockedtool", "./BlockedTool.exe"):
        assert apply(registry, "RunCommand", executable=name) == {
            "ok": False, "error": "command_blocked", "result": "此命令在黑名单中，不允许执行！",
        }
    assert apply(registry, "RunCommand", executable="python", args=["-V"], cwd="..")["error"] == "invalid_path"
    assert apply(registry, "RunCommand", executable="python", args=["-c", "print(1)"], cwd="..")["error"] == "invalid_path"
    assert launches == []
    assert apply(registry, "RunCommand", executable="python.exe", args=["-V"])["ok"]
    executable, argv, cwd, _ = launches[0]
    assert Path(executable).is_absolute() and cwd == Path(executable).parent
    assert argv == ["-I", "-S", "--version"]

    created = apply(registry, "WriteFile", path="new.txt", content="new")
    overwritten = apply(registry, "WriteFile", path="note.txt", content="replaced", overwrite=True)
    edited = apply(registry, "EditFile", path="note.txt", old_text="replaced", new_text="edited")
    deleted = apply(registry, "DeleteFile", path="new.txt")
    if mode is PermissionMode.PLAN:
        assert [result["error"] for result in (created, overwritten, edited, deleted)] == [
            "permission_plan_read_only"
        ] * 4
        assert not (root / "new.txt").exists()
    else:
        assert all(result["ok"] for result in (created, overwritten, edited, deleted))
        assert deleted["result"] == {"path": "new.txt"} and not (root / "new.txt").exists()
        assert apply(registry, "WriteFile", path="note.txt", content="another")["error"] == "already_exists"


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_external_operations_follow_permission_modes(local_policy, mode, monkeypatch):
    from smooth_code.tools import commands

    root, rules = local_policy
    outside = root.parent / "outside"
    outside.mkdir()
    note = outside / "note.txt"
    note.write_text("before", encoding="utf-8")
    new = outside / "new.txt"
    obsolete = outside / "obsolete.txt"
    obsolete.touch()
    seen, launches = [], []

    async def confirm(request):
        seen.append(request)
        return Approval.ONCE

    async def fake_run(executable, args, cwd, timeout, *, env):
        launches.append((args, cwd))
        return {"exit_code": 0}

    monkeypatch.setattr(commands, "_run_process", fake_run)
    registry = create_tool_registry(root, rule_store=rules, permission_mode=mode, confirm=confirm)
    assert apply(registry, "ReadFile", path=str(note))["result"]["path"] == note.as_posix()
    assert apply(registry, "RunCommand", executable="python", args=["-V"], cwd=str(outside))["ok"]
    if mode is PermissionMode.DEFAULT:
        async def deny(_request):
            return Approval.DENY

        denied = create_tool_registry(root, rule_store=rules, confirm=deny)
        assert apply(denied, "DeleteFile", path=str(obsolete))["error"] == "permission_denied"
        assert obsolete.exists()
    writes = [
        apply(registry, "WriteFile", path=str(new), content="created"),
        apply(registry, "WriteFile", path=str(note), content="after", overwrite=True),
        apply(registry, "EditFile", path=str(note), old_text="after", new_text="edited"),
        apply(registry, "DeleteFile", path=str(obsolete)),
        apply(registry, "RunCommand", executable="python", args=["-c", "print(1)"], cwd=str(outside)),
    ]
    if mode is PermissionMode.PLAN:
        assert [item["error"] for item in writes] == ["permission_plan_read_only"] * 5
        assert not new.exists() and note.read_text(encoding="utf-8") == "before"
        assert obsolete.exists()
        assert len(launches) == 1
    else:
        assert all(item["ok"] for item in writes)
        assert new.read_text(encoding="utf-8") == "created" and note.read_text(encoding="utf-8") == "edited"
        assert writes[3]["result"] == {"path": obsolete.as_posix()} and not obsolete.exists()
        assert launches[-1] == (["-c", "print(1)"], outside)
    expected = {
        PermissionMode.PLAN: [Operation.READ, Operation.COMMAND],
        PermissionMode.DEFAULT: [Operation.READ, Operation.COMMAND, Operation.CREATE, Operation.WRITE,
                                 Operation.WRITE, Operation.DELETE, Operation.COMMAND],
        PermissionMode.TRUST: [],
    }
    assert [item.operation for item in seen] == expected[mode]
    assert all(item.outside_workspace for item in seen)
    assert apply(registry, "ReadFile", path=str(outside / "auth.json"))["error"] == "excluded_path"
    blocked = apply(registry, "RunCommand", executable="rm", args=["-rf", str(root.parent)], cwd=str(outside))
    assert blocked["error"] == "command_blocked"


def test_external_permanent_approval_is_exact_and_serialized(local_policy):
    root, rules = local_policy
    target = root.parent / "external.txt"
    target.write_text("outside", encoding="utf-8")
    seen = []

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def confirm(request):
            seen.append(request)
            entered.set()
            await release.wait()
            return Approval.ALWAYS

        registry = create_tool_registry(root, rule_store=rules, confirm=confirm)
        first = asyncio.create_task(invoke(registry, "ReadFile", path=str(target)))
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = asyncio.create_task(invoke(registry, "ReadFile", path=str(target)))
        await asyncio.sleep(0)
        assert len(seen) == 1
        release.set()
        assert all(item["ok"] for item in await asyncio.gather(first, second))

    asyncio.run(run())
    assert len(seen) == 1
    registry = create_tool_registry(root, rule_store=RuleStore(rules.directory), permission_mode=PermissionMode.PLAN)
    assert apply(registry, "ReadFile", path=str(target))["ok"]
    assert apply(registry, "ReadFile", path=str(target), start_line=2)["error"] == "permission_confirmation_required"
    assert apply(registry, "SearchText", path=str(target), query="outside")["error"] == "permission_confirmation_required"
    other = root / "other"
    other.mkdir()
    registry = create_tool_registry(other, rule_store=rules)
    assert apply(registry, "ReadFile", path=str(target))["error"] == "permission_confirmation_required"


def test_external_denial_and_changed_parent_stop_execution(local_policy):
    root, rules = local_policy
    outside = root.parent / "outside"
    outside.mkdir()
    target = outside / "new.txt"
    arguments = {"path": str(target), "content": "created"}

    async def deny(_request):
        return Approval.DENY

    async def move_parent(_request):
        outside.rename(outside.with_name("moved"))
        outside.mkdir()
        return Approval.ALWAYS

    for confirm, error in ((deny, "permission_denied"), (move_parent, "permission_target_changed")):
        registry = create_tool_registry(root, rule_store=rules, confirm=confirm)
        assert apply(registry, "WriteFile", **arguments)["error"] == error
        assert not target.exists() and not rules.directory.exists()

    registry = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.TRUST,
                                    allow_external_paths=False)
    assert apply(registry, "ReadFile", path=str(target))["error"] == "path_outside_workspace"


def test_external_file_grant_does_not_become_a_directory_grant(local_policy):
    root, rules = local_policy
    target = root.parent / "external"
    target.write_text("needle", encoding="utf-8")
    arguments = {"path": str(target), "query": "needle"}

    async def confirm(_request):
        return Approval.ALWAYS

    registry = create_tool_registry(root, rule_store=rules, confirm=confirm)
    assert apply(registry, "SearchText", **arguments)["ok"]
    target.unlink()
    target.mkdir()
    registry = create_tool_registry(root, rule_store=rules)
    assert apply(registry, "SearchText", **arguments)["error"] == "permission_confirmation_required"


def test_session_approval_reuses_exact_grants_without_persisting(local_policy, monkeypatch):
    from smooth_code.tools import commands

    root, rules = local_policy
    grants = set()
    command = {"executable": "python", "args": ["-c", "print(1)"]}

    async def confirm(request):
        assert request.session_available
        return Approval.SESSION

    async def fake_run(executable, args, cwd, timeout, *, env):
        return {"exit_code": 0}

    monkeypatch.setattr(commands, "_run_process", fake_run)
    original = create_tool_registry(root, rule_store=rules, session_grants=grants, confirm=confirm)
    assert apply(original, "RunCommand", **command)["ok"]
    same_session = create_tool_registry(root, rule_store=rules, session_grants=grants)
    assert apply(same_session, "RunCommand", **command)["ok"]
    assert apply(same_session, "RunCommand", **(command | {"args": ["-c", "print(2)"]}))["error"] == (
        "permission_confirmation_required"
    )
    elsewhere = create_tool_registry(root, rule_store=rules, session_grants=set())
    assert apply(elsewhere, "RunCommand", **command)["error"] == "permission_confirmation_required"
    plan = create_tool_registry(root, rule_store=rules, session_grants=grants, permission_mode=PermissionMode.PLAN)
    assert apply(plan, "RunCommand", **command)["error"] == "permission_plan_read_only"
    assert not rules.directory.exists()


def test_terminal_session_choice_requires_session():
    async def run(available):
        sink = io.StringIO()
        choices = iter(["s", "d"])

        async def read():
            return next(choices)

        confirm = TerminalConfirmation(Console(file=sink), read=read)
        decision = await confirm(ApprovalRequest("EditFile", "local", Operation.WRITE, None, {},
                                                 session_available=available))
        assert ("[s] 本会话允许" in sink.getvalue()) is available
        assert "等待审批" in sink.getvalue()
        return decision

    assert asyncio.run(run(True)) is Approval.SESSION
    assert asyncio.run(run(False)) is Approval.DENY


def test_audited_command_runs_in_a_real_process(local_policy):
    root, rules = local_policy
    registry = create_tool_registry(root, rule_store=rules)
    result = apply(registry, "RunCommand", executable="python", args=["--version"])
    assert result["ok"], result
    assert result["result"]["exit_code"] == 0
    assert result["result"]["stdout"].startswith("Python 3.12")


@pytest.mark.parametrize(("interpreter", "flags", "filename"), [
    ("python", ["-X", "utf8"], "check.py"),
    ("bash", [], "check.sh"),
    ("node", [], "check.mjs"),
    ("pwsh", ["-NoProfile", "-File"], "check.ps1"),
    ("ruby", [], "check.rb"),
    ("perl", [], "check.pl"),
    ("php", [], "check.php"),
])
def test_workspace_script_bypasses_approval_only_in_default(local_policy, monkeypatch, interpreter, flags, filename):
    from smooth_code.tools import commands

    root, rules = local_policy
    bin_dir = root.parent / "bin"
    bin_dir.mkdir()
    program = bin_dir / (interpreter + (".exe" if os.name == "nt" else ""))
    program.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(bin_dir))
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / filename).touch()
    outside_script = root.parent / filename
    outside_script.touch()
    launches = []

    async def run(executable, args, cwd, timeout, *, env):
        launches.append((args, cwd))
        return {"exit_code": 0}

    monkeypatch.setattr(commands, "_run_process", run)
    default = create_tool_registry(root, rule_store=rules)
    args = [*flags, filename, "--example"]
    assert apply(default, "RunCommand", executable=interpreter, args=args, cwd="scripts")["ok"]
    assert launches == [(args, scripts)]
    assert apply(default, "RunCommand", executable=interpreter, args=[*flags, str(outside_script)],
                 cwd="scripts")["error"] == "permission_confirmation_required"
    assert apply(default, "RunCommand", executable=interpreter, args=[*flags, str(scripts / filename)],
                 cwd=str(root.parent))["error"] == "permission_confirmation_required"
    assert apply(default, "RunCommand", executable=interpreter, args=[*flags, f"missing{Path(filename).suffix}"],
                 cwd="scripts")["error"] == "permission_confirmation_required"
    planned = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.PLAN)
    assert apply(planned, "RunCommand", executable=interpreter, args=args, cwd="scripts")["error"] == "permission_plan_read_only"
    denied = create_tool_registry(root, rule_store=rules, command_denylist=(interpreter,))
    assert apply(denied, "RunCommand", executable=interpreter, args=args, cwd="scripts")["error"] == "command_blocked"
    assert launches == [(args, scripts)]


def test_workspace_python_script_runs_without_confirmation(local_policy):
    root, rules = local_policy
    (root / "attention.py").write_text("print('script executed')\n", encoding="utf-8")
    registry = create_tool_registry(root, rule_store=rules)
    result = apply(registry, "RunCommand", executable="python", args=["-X", "utf8", "attention.py"])
    assert result["ok"] and result["result"]["stdout"].splitlines() == ["script executed"]


def test_ordinary_commands_follow_modes_and_exact_approval(local_policy, monkeypatch):
    root, rules = local_policy
    subdir = root / "tests"
    subdir.mkdir()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "must-not-reach-the-child")
    (subdir / "test_probe.py").write_text(
        "import os\nfrom pathlib import Path\n\ndef test_probe():\n"
        "    assert Path.cwd().name == 'tests'\n    assert 'DEEPSEEK_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    command = {"executable": "python", "args": ["-m", "pytest", "-q"], "cwd": "tests"}
    seen = []

    async def approve(request):
        seen.append(request)
        return Approval.ALWAYS

    registry = create_tool_registry(root, rule_store=rules)
    assert apply(registry, "RunCommand", **command)["error"] == "permission_confirmation_required"
    registry = create_tool_registry(root, rule_store=rules, confirm=approve)
    result = apply(registry, "RunCommand", **command)
    assert result["ok"] and "1 passed" in result["result"]["stdout"]
    request, = seen
    assert request.operation is Operation.COMMAND and request.target == subdir
    assert Path(request.arguments["executable"]).is_absolute() and request.arguments["args"] == command["args"]

    registry = create_tool_registry(root, rule_store=rules)
    assert apply(registry, "RunCommand", **command)["ok"]
    for change in ({"args": ["-c", "print(1)"]}, {"cwd": "."}):
        assert apply(registry, "RunCommand", **(command | change))["error"] == "permission_confirmation_required"
    blocked = create_tool_registry(root, rule_store=rules, command_denylist=("python",))
    assert apply(blocked, "RunCommand", **command)["error"] == "command_blocked"
    planned = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.PLAN)
    assert apply(planned, "RunCommand", **command)["error"] == "permission_plan_read_only"
    trusted = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.TRUST)
    result = apply(trusted, "RunCommand", executable="python", args=["-c", "print('trusted')"])
    assert result["ok"] and result["result"]["stdout"].splitlines() == ["trusted"]


@pytest.mark.parametrize("decision", [Approval.ONCE, Approval.DENY])
def test_command_confirmation_is_not_persisted(local_policy, decision):
    root, rules = local_policy

    async def confirm(_request):
        return decision

    command = {"executable": "python", "args": ["-c", "print(1)"]}
    registry = create_tool_registry(root, rule_store=rules, confirm=confirm)
    result = apply(registry, "RunCommand", **command)
    assert result["ok"] is (decision is Approval.ONCE)
    if decision is Approval.DENY:
        assert result["error"] == "permission_denied"
    assert not rules.directory.exists()


def test_command_resolution_checks_real_name_and_skips_implicit_workdir(local_policy, monkeypatch):
    root, rules = local_policy
    executable = root / "blocked.exe"
    executable.touch(mode=0o700)
    alias = root / "alias.exe"
    alias.touch(mode=0o700)
    monkeypatch.setenv("PATH", ".")
    registry = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.TRUST,
                                    command_denylist=("blocked",))
    assert apply(registry, "RunCommand", executable="alias.exe")["error"] == "command_start_failed"

    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        return original_resolve(executable if path == alias else path, *args, **kwargs)

    # Simulate a symlink target on Windows accounts without symlink creation privileges.
    monkeypatch.setattr(Path, "resolve", resolve)
    assert apply(registry, "RunCommand", executable="./alias.exe")["error"] == "command_blocked"


def test_permanent_rule_matches_only_exact_arguments_and_workspace(local_policy):
    root, rules = local_policy
    target = root.parent / "note.txt"
    target.write_bytes(b"before")
    seen = []

    async def approve(request):
        seen.append(request)
        return Approval.ALWAYS

    registry = create_tool_registry(root, rule_store=rules, confirm=approve)
    args = {"path": str(target), "content": "approved", "overwrite": True}
    assert apply(registry, "WriteFile", **args)["ok"]
    assert seen[0].target == target and seen[0].arguments["content"] == "approved"
    assert seen[0].operation is Operation.WRITE
    with closing(sqlite3.connect(rules.directory / "rules.sqlite3")) as db:
        rows = db.execute("SELECT fingerprint FROM grants").fetchall()
    assert len(rows) == 1 and len(rows[0][0]) == 64

    registry = create_tool_registry(root, rule_store=RuleStore(rules.directory))
    assert apply(registry, "WriteFile", **(args | {"path": target.as_posix()}))["ok"]
    for changed in ({"content": "changed"}, {"path": str(target.with_name("another.txt"))}):
        assert apply(registry, "WriteFile", **(args | changed))["error"] == "permission_confirmation_required"
    assert apply(registry, "ReadFile", path="protected-rules/rules.sqlite3")["error"] == "excluded_path"
    assert apply(registry, "ListDirectory")["result"]["entries"] == []
    other = root / "other-workspace"
    other.mkdir()
    registry = create_tool_registry(other, rule_store=rules)
    assert apply(registry, "WriteFile", **args)["error"] == "permission_confirmation_required"
    planned = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.PLAN)
    assert apply(planned, "WriteFile", **args)["error"] == "permission_plan_read_only"


@pytest.mark.parametrize("decision", [Approval.ONCE, Approval.DENY])
def test_one_time_and_denied_decisions_are_not_persisted(local_policy, decision):
    root, rules = local_policy
    target = root.parent / "note.txt"
    target.write_bytes(b"before")

    async def respond(_request):
        return decision

    approved = create_tool_registry(root, rule_store=rules, confirm=respond)
    result = apply(approved, "EditFile", path=str(target), old_text="before", new_text="after")
    assert result["ok"] is (decision is Approval.ONCE)
    assert target.read_bytes() == (b"after" if decision is Approval.ONCE else b"before")
    assert not rules.directory.exists()
    unapproved = create_tool_registry(root, rule_store=rules)
    assert apply(unapproved, "EditFile", path=str(target), old_text="after", new_text="again")["error"] == (
        "permission_confirmation_required"
    )


def test_changed_target_and_failed_rule_save_stop_execution(local_policy, monkeypatch):
    root, rules = local_policy
    target = root.parent / "note.txt"
    target.write_bytes(b"before")

    async def modify(_request):
        target.write_bytes(b"concurrent change")
        return Approval.ALWAYS

    registry = create_tool_registry(root, rule_store=rules, confirm=modify)
    result = apply(registry, "WriteFile", path=str(target), overwrite=True, content="tool change")
    assert result["error"] == "permission_target_changed"
    assert target.read_bytes() == b"concurrent change"
    assert not rules.directory.exists()

    async def always(_request):
        return Approval.ALWAYS

    def fail(_fingerprint):
        raise sqlite3.OperationalError("store is read-only")

    monkeypatch.setattr(rules, "remember", fail)
    registry = create_tool_registry(root, rule_store=rules, confirm=always)
    result = apply(registry, "WriteFile", path=str(target), overwrite=True, content="tool change")
    assert result["error"] == "permission_rule_unavailable"
    assert target.read_bytes() == b"concurrent change"


def test_external_hardlink_is_blocked_in_trust_mode(local_policy):
    root, rules = local_policy
    outside = root.parent / "outside.txt"
    outside.write_bytes(b"outside")
    try:
        os.link(outside, root / "alias.txt")
    except OSError:
        pytest.skip("Hardlinks unavailable")
    registry = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.TRUST)
    assert apply(registry, "ReadFile", path="alias.txt")["error"] == "path_link_blocked"
    assert apply(registry, "WriteFile", path="alias.txt", overwrite=True, content="new")["error"] == "path_link_blocked"
    assert apply(registry, "DeleteFile", path="alias.txt")["error"] == "path_link_blocked"
    assert apply(registry, "ReadFile", path=str(outside))["error"] == "path_link_blocked"
    assert outside.read_bytes() == b"outside"


def test_delete_requires_an_existing_regular_unprotected_file(local_policy):
    root, rules = local_policy
    (root / "directory").mkdir()
    (root / "auth.json").write_bytes(b"protected")
    registry = create_tool_registry(root, rule_store=rules)
    assert apply(registry, "DeleteFile", path="directory")["error"] == "not_file"
    assert apply(registry, "DeleteFile", path="missing.txt")["error"] == "not_found"
    assert apply(registry, "DeleteFile", path="auth.json")["error"] == "excluded_path"
    assert (root / "directory").is_dir() and (root / "auth.json").read_bytes() == b"protected"


def test_mock_mcp_scope_and_undeclared_plugins(local_policy):
    root, rules = local_policy
    (root / "readme.txt").write_bytes(b"readable")
    performed = []

    async def handler(arguments):
        performed.append(arguments)
        return Path(arguments["path"]).read_text(encoding="utf-8")

    def mock(name, access):
        definition = ToolDefinition(function=FunctionDefinition(name=name, parameters={
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
        }))
        return Tool(definition, handler, access)

    registry = create_tool_registry(root, rule_store=rules, permission_mode=PermissionMode.PLAN)
    registry.register(mock("mcp_read", ToolAccess(Operation.READ, "path", source="mcp:test")))
    registry.register(mock("mcp_write", ToolAccess(Operation.WRITE, "path", source="mcp:test")))
    registry.register(mock("unknown_mcp", None))
    assert apply(registry, "mcp_read", path="readme.txt")["result"] == "readable"
    assert apply(registry, "mcp_read", path="../outside.txt")["error"] == "invalid_path"
    assert apply(registry, "mcp_read", path=str(root.parent / "outside.txt"))["error"] == "path_outside_workspace"
    assert apply(registry, "mcp_write", path="readme.txt")["error"] == "permission_plan_read_only"
    assert apply(registry, "unknown_mcp", path="readme.txt")["error"] == "permission_undeclared"
    assert performed == [{"path": str(root / "readme.txt")}]
    assert apply(ToolRegistry(), "unknown_mcp", path="readme.txt")["error"] == "unknown_tool"


def test_terminal_confirmation_expands_and_sanitizes_preview():
    sink = io.StringIO()
    choices = iter(["v", "p"])

    async def read():
        return next(choices)

    request = ApprovalRequest("EditFile", "mcp:\x1bsource", Operation.WRITE, Path("note.txt"),
                              {"new_text": "X" * 1500 + "hidden-token\x1b"}, outside_workspace=True)
    confirm = TerminalConfirmation(Console(file=sink, width=160), secret="hidden-token", read=read)
    assert asyncio.run(confirm(request)) is Approval.ALWAYS
    output = sink.getvalue()
    assert "查看完整参数" in output and "已隐藏" in output and "工作区外路径" in output
    assert "hidden-token" not in output and "\x1b" not in output


def test_confirmation_without_terminal_denies_without_prompt(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    sink = io.StringIO()
    request = ApprovalRequest("EditFile", "local", Operation.WRITE, Path("note.txt"), {})
    assert asyncio.run(TerminalConfirmation(Console(file=sink))(request)) is Approval.DENY
    assert sink.getvalue() == ""


def test_cancelled_approval_does_not_execute_or_persist(local_policy):
    root, rules = local_policy
    target = root.parent / "note.txt"
    target.write_bytes(b"before")

    async def run():
        waiting = asyncio.Event()

        async def block(_request):
            waiting.set()
            await asyncio.Future()

        registry = create_tool_registry(root, rule_store=rules, confirm=block)
        task = asyncio.create_task(invoke(registry, "EditFile", path=str(target), old_text="before", new_text="after"))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert not rules.directory.exists()
    assert target.read_bytes() == b"before"

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import MemorySettings, Settings
from smooth_code.llm.base import FunctionCall, ToolCall
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.teams import actors as actor_module
from smooth_code.teams import cli as team_cli
from smooth_code.teams.git import Git
from smooth_code.teams import interactive
from smooth_code.teams.models import Plan, Review, worktree_path
from smooth_code.teams.process import run_process
from smooth_code.teams.runner import TeamRun, TestCommand
from smooth_code.teams.store import TeamStore
from smooth_code.security.models import PermissionMode
from smooth_code.tools.registry import ToolRegistry
from smooth_code.utils.exceptions import TeamError


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, encoding="utf-8").stdout.strip()


@pytest.fixture
def repo():
    with TemporaryDirectory(prefix="smooth-team-") as directory:
        root = Path(directory) / "project"
        root.mkdir()
        _git(root, "init", "-b", "main")
        _git(root, "config", "user.name", "Test")
        _git(root, "config", "user.email", "test@localhost")
        _git(root, "config", "commit.gpgsign", "false")
        (root / "shared.txt").write_text("original\n", encoding="utf-8")
        _git(root, "add", "shared.txt")
        _git(root, "commit", "-m", "base")
        yield root


def _plan(*dependencies):
    return {
        "approach": "Implement independent changes",
        "integration": "Merge after dependency review",
        "tasks": [
            {"task_id": f"task_{index:03}", "description": f"Build {index}",
             "dependencies": list(deps), "acceptance_criteria": f"Check {index}"}
            for index, deps in enumerate(dependencies, 1)
        ],
    }


def _response(content=None, *, tool=None, arguments=None):
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"id": tool, "type": "function", "function": {
            "name": tool, "arguments": json.dumps(arguments),
        }}]
    return httpx.Response(200, json={"id": "reply", "model": "deepseek-flash", "choices": [{
        "index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop",
    }]})


def _command(script="pass"):
    return json.dumps([sys.executable, "-I", "-c", script])


def _mock(monkeypatch, auth, answer, *, settings=None):
    monkeypatch.setattr(team_cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(team_cli, "load_settings", lambda _: settings or Settings())
    monkeypatch.setattr(actor_module, "AsyncDeepSeekClient", lambda auth, settings, *, purpose, **options:
                        AsyncDeepSeekClient(auth, settings, purpose=purpose,
                                            transport=httpx.MockTransport(lambda req: answer(purpose, req)), **options))


def _run(repo, script="pass"):
    return CliRunner().invoke(cli.app, ["team", "run", "build the project", "--workspace", str(repo),
                                       "--test-command-json", _command(script)])


async def _dispatch(registry, name, **arguments):
    call = ToolCall(id=name, function=FunctionCall(name=name, arguments=json.dumps(arguments)))
    return json.loads((await registry.dispatch(call)).content)


def test_team_tools_preserve_errors_in_tool_results(repo):
    (repo / "untracked-report.md").write_text("Existing report", encoding="utf-8")
    teams = interactive.InteractiveTeams(repo, repo, lambda _: None)
    registry = ToolRegistry(teams.tools("test-session", PermissionMode.DEFAULT, automated=False))

    async def run():
        assert await _dispatch(registry, "ProposeTeam", task="Analyze the chapters") == {
            "ok": False, "error": "team_proposal_failed", "result": "源工作区含未提交改动，已停止创建团队。",
        }
        assert await _dispatch(registry, "TeamStatus", team_id="default") == {
            "ok": False, "error": "team_status_unavailable", "result": "团队 ID 无效。",
        }
        assert await _dispatch(registry, "SendTeamMessage", team_id="default", recipient="agent_1", text="hello") == {
            "ok": False, "error": "team_message_rejected", "result": "团队 ID 无效。",
        }

    asyncio.run(run())
    assert not (repo.parent / ".smooth-code-worktrees").exists()


def test_team_proposal_requests_missing_test_command(repo, auth, monkeypatch):
    def answer(purpose, _request):
        assert purpose == "team_plan"
        return _response(json.dumps({"plan": _plan(()), "test_command": None}))

    _mock(monkeypatch, auth, answer)
    actors = actor_module.Actors(auth, Settings(), team_cli.TokenCounter(None), ())
    teams = interactive.InteractiveTeams(repo, repo, lambda _: None)
    monkeypatch.setattr(teams, "_actors", lambda: actors)
    registry = ToolRegistry(teams.tools("test-session", PermissionMode.DEFAULT, automated=False))
    assert asyncio.run(_dispatch(registry, "ProposeTeam", task="Analyze the chapters")) == {
        "ok": False, "error": "team_test_command_needed", "result": "请用户提供测试程序和参数。",
    }
    assert not (repo.parent / ".smooth-code-worktrees").exists()


@pytest.mark.parametrize("deps", [[("task_002",), ("task_001",)], [("task_099",)], [("task_001",)], [(), ("task_001",) * 2]])
def test_invalid_team_graph(deps):
    with pytest.raises(ValidationError):
        Plan.model_validate(_plan(*deps))


@pytest.mark.parametrize("denied, read_only", [(False, False), (True, False), (False, True)])
def test_team_command_permissions(repo, auth, monkeypatch, denied, read_only):
    audit = repo.parent / "audit"
    audit.mkdir()
    settings = Settings.model_validate({"permissions": {"command_denylist": ["git"] if denied else []}})
    results = []

    def answer(purpose, request):
        assert purpose == "team_worker"
        payload = json.loads(request.content)
        names = {tool["function"]["name"] for tool in payload["tools"]}
        assert ("RunCommand" in names) is not read_only
        assert ("DeleteFile" in names) is not read_only
        last = payload["messages"][-1]
        if read_only:
            return _response("done")
        if last["role"] != "tool":
            return _response(tool="RunCommand", arguments={"executable": "git", "args": ["rev-parse", "--is-inside-work-tree"]})
        results.append(json.loads(last["content"]))
        return _response("done")

    _mock(monkeypatch, auth, answer, settings=settings)
    actors = actor_module.Actors(auth, settings, team_cli.TokenCounter(None), ())
    assert asyncio.run(actors.work(repo, audit, "check the command", read_only=read_only)) == "done"
    if read_only:
        assert not results
    else:
        result, = results
        assert result["ok"] is not denied
        if denied:
            assert result["error"] == "command_blocked"
            assert result["result"] == "此命令在黑名单中，不允许执行！"
        else:
            assert result["result"]["stdout"].splitlines() == ["true"]


def test_all_ready_tasks_run_concurrently_with_fixed_roster(repo, auth, monkeypatch):
    draft = _plan(*([()] * 10), tuple(f"task_{index:03}" for index in range(1, 10)))
    draft["tasks"][-1]["task_id"] = "task_1000"
    plan = Plan.model_validate(draft)

    async def run():
        git = await Git.open(repo)
        actors = actor_module.Actors(auth, Settings(), team_cli.TokenCounter(None), ())
        team = TeamRun(git, await git.checkout(), plan, TestCommand(_command()), actors,
                       progress=lambda _: None, approve_test=lambda *_: False)
        roster = {name: entry.assigned_agent for name, entry in team.state.tasks.items()}
        team.store.initialize(team.state)
        started = set()
        ready = asyncio.Event()
        dependent = asyncio.Event()

        async def worker(task):
            started.add(task.task_id)
            if task.task_id == "task_1000":
                dependent.set()
            else:
                if len(started) == 10:
                    ready.set()
                await ready.wait()
                if task.task_id == "task_010":
                    await dependent.wait()
            team._status(task, "succeeded")

        monkeypatch.setattr(team, "_run_task", worker)
        await asyncio.wait_for(team._schedule(), 5)
        assert started == set(roster) and len(set(roster.values())) == 11
        assert {name: entry.assigned_agent for name, entry in team.state.tasks.items()} == roster

    asyncio.run(run())


def test_shell_proposal_resumes_fixed_team_and_reapproves_test(repo, auth, monkeypatch, agent_project):
    subdirectory = repo / "nested"
    subdirectory.mkdir()
    (repo / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    _git(repo, "add", "pytest.ini")
    _git(repo, "commit", "-m", "test configuration")
    user_prompt = "Create a team to implement this"
    settings = Settings(memory=MemorySettings(enabled=False))
    approvals = []
    completed_workers = []
    interrupted_worker = asyncio.Event()

    async def answer(purpose, request):
        messages = json.loads(request.content)["messages"]
        if purpose == "team_plan":
            assert "testpaths = tests" in json.loads(messages[-1]["content"])["test_configuration"]["pytest.ini"]
            return _response(json.dumps({"plan": _plan(()), "test_command": json.loads(_command())}))
        if purpose == "team_review":
            return _response('{"accepted":true,"findings":"Verified the patch"}')
        assert purpose == "team_worker"
        if messages[-1]["role"] == "user" and "只读方式答复" in messages[-1]["content"]:
            assert "later question" in messages[-1]["content"]
            return _response("Persistent teammate reply")
        if messages[-1]["role"] == "user":
            return _response(tool="WriteFile", arguments={"path": "result.txt", "content": "done"})
        if not interrupted_worker.is_set():
            interrupted_worker.set()
            await asyncio.Future()
        completed_workers.append(1)
        return _response("Finished task")

    _mock(monkeypatch, auth, answer, settings=settings)
    monkeypatch.setattr(interactive, "load_auth", lambda _: auth)
    monkeypatch.setattr(interactive, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)

    def lead(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            assert messages[-1]["content"] == user_prompt
            return _response(tool="ProposeTeam", arguments={"task": user_prompt})
        assert json.loads(messages[-1]["content"])["result"]["status"] == "proposed"
        return _response("Waiting for approval")

    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **options:
                        AsyncDeepSeekClient(auth, settings, transport=httpx.MockTransport(lead), **options))
    shell = CliRunner().invoke(cli.app, ["shell", "--workspace", str(subdirectory), "--no-stream", "--no-mcp"],
                                input=f"{user_prompt}\n/exit\n")
    assert shell.exit_code == 0, (shell.exception, shell.output)
    team_id = re.search(r"team_[0-9a-f]{32}", shell.output)[0]
    session_id = re.search(r"session_[0-9a-f]{32}", shell.stderr)[0]

    async def until(predicate):
        async with asyncio.timeout(20):
            while not predicate():
                await asyncio.sleep(0.02)

    async def run():
        git = await Git.open(repo)
        store = TeamStore(git.team_root, team_id)
        assert store.load().status == "proposed"
        assert list((store.directory / "worktrees").iterdir()) == []
        first = interactive.InteractiveTeams(agent_project, subdirectory, approvals.append)
        try:
            await first.command(session_id, ["approve", team_id], PermissionMode.DEFAULT, terminal=True)
            await asyncio.wait_for(interrupted_worker.wait(), 20)
        finally:
            await first.close()
        assert store.load().status == "cancelled"
        interrupted = store.load().tasks["task_001"]
        original_worktree = worktree_path(store.directory, "task_001")
        assert (original_worktree / "result.txt").read_text(encoding="utf-8") == "done"

        second = interactive.InteractiveTeams(agent_project, subdirectory, approvals.append)
        try:
            await second.command(session_id, ["retry", team_id, "task_001"], PermissionMode.DEFAULT, terminal=True)
            await until(lambda: store.load().approval is not None)
            before = store.load()
            assert before.tasks["task_001"].assigned_agent == interrupted.assigned_agent
            assert before.tasks["task_001"].attempt == 2
            assert (original_worktree / "result.txt").exists()
        finally:
            await second.close()
        assert store.load().status == "cancelled"
        assert store.load().test_attempt == 0
        assert list((store.directory / "worktrees").glob("integration*"))

        third = interactive.InteractiveTeams(agent_project, subdirectory, approvals.append)
        try:
            await third.command(session_id, ["resume", team_id], PermissionMode.DEFAULT, terminal=True)
            await until(lambda: store.load().approval is not None)
            waiting = store.load()
            assert waiting.tasks == before.tasks
            assert waiting.integration_branch != before.integration_branch
            await third.command(session_id, ["approve", team_id], PermissionMode.DEFAULT, terminal=True)
            await until(lambda: store.load().status == "succeeded")
            assert completed_workers == [1]
            await until(lambda: team_id not in third._tasks)
            tools = third.tools(session_id, PermissionMode.DEFAULT, automated=False)
            send = next(tool for tool in tools if tool.name == "SendTeamMessage")
            await send.execute({"team_id": team_id, "recipient": "agent_1", "text": "later question"})
            await until(lambda: any(message.text == "Persistent teammate reply" for message in store.load().messages))
            assert store.load().tasks["task_001"].worker_session == before.tasks["task_001"].worker_session
            assert third.next_events(session_id) is not None
        finally:
            await third.close()

    asyncio.run(run())


@pytest.mark.parametrize("change", ["decline", "new_head", "dirty"])
def test_confirmation_precedes_worktrees_and_rechecks_source(repo, auth, monkeypatch, change):
    seen = []
    before = _git(repo, "worktree", "list", "--porcelain")

    def answer(purpose, _request):
        assert purpose == "team_plan"
        seen.append(purpose)
        return _response(json.dumps(_plan((), ())))

    def confirm(_):
        assert not (repo.parent / ".smooth-code-worktrees").exists()
        assert _git(repo, "worktree", "list", "--porcelain") == before
        if change == "new_head":
            _git(repo, "commit", "--allow-empty", "-m", "source moved")
            return True
        return False

    if change == "dirty":
        (repo / "local.txt").write_text("user change", encoding="utf-8")
    _mock(monkeypatch, auth, answer)
    monkeypatch.setattr(team_cli, "_confirm", confirm)
    result = _run(repo)
    assert result.exit_code == (0 if change == "decline" else 1), (result.exception, result.output)
    assert not (repo.parent / ".smooth-code-worktrees").exists()
    assert seen == ([] if change == "dirty" else ["team_plan"])


def test_cli_dag_runs_parallel_workers_then_integrates_and_cleans_up(repo, auth, monkeypatch):
    initial = _git(repo, "rev-parse", "HEAD")
    index = (repo / ".git" / "index").read_bytes()
    started = set()
    gate = asyncio.Event()
    confirms = []

    async def answer(purpose, request):
        data = json.loads(request.content)
        if purpose == "team_plan":
            return _response(json.dumps(_plan((), (), ("task_001", "task_002"))))
        if purpose == "team_review":
            audit = json.loads(data["messages"][-1]["content"])
            assert "diff --git" in audit["git_diff"]
            return _response('{"accepted":true,"findings":"Verified the actual patch"}')
        assert purpose == "team_worker"
        messages = data["messages"]
        task = re.search(r"task_(\d{3})", messages[1]["content"])[1]
        results = [json.loads(row["content"]) for row in messages if row["role"] == "tool"]
        assert all(row["ok"] for row in results), results
        if not results and task in ("001", "002"):
            started.add(task)
            if len(started) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 5)
        if task == "003" and not results:
            assert started == {"001", "002"}
            return _response(tool="ReadFile", arguments={"path": "001.txt"})
        if task == "003" and len(results) == 1:
            assert results[0]["result"]["content"] == "001"
        if not results or task == "003" and len(results) == 1:
            return _response(tool="WriteFile", arguments={"path": f"{task}.txt", "content": task})
        return _response(f"{task} complete")

    def confirm(prompt):
        confirms.append(prompt)
        return True

    _mock(monkeypatch, auth, answer)
    monkeypatch.setattr(team_cli, "_confirm", confirm)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "never-inherit-test-credential")
    result = _run(repo, "import os; from pathlib import Path; assert 'DEEPSEEK_API_KEY' not in os.environ; "
                        "assert all(Path(f'{i:03}.txt').read_text() == f'{i:03}' "
                        "for i in range(1, 4))")
    assert result.exit_code == 0, (result.exception, result.output)
    identifier = re.search(r"team_[0-9a-f]{32}", result.output)[0]
    root = asyncio.run(Git.open(repo)).team_root
    store = TeamStore(root, identifier)
    state = store.load()
    assert state.status == "succeeded"
    assert state.test_exit_code == 0 and len(confirms) == 2
    assert len(set(entry.branch for entry in state.tasks.values())) == 3
    assert all(entry.status == "succeeded" and entry.commit for entry in state.tasks.values())
    assert len(list((store.directory / "audit").glob("task_*/data/sessions/session_*"))) == 3
    assert _git(repo, "rev-parse", "HEAD") == initial
    assert (repo / ".git" / "index").read_bytes() == index
    assert _git(repo, "status", "--porcelain") == ""
    assert _git(repo, "show", f"{state.integration_branch}:003.txt") == "003"

    check = CliRunner().invoke(cli.app, ["team", "status", identifier, "--workspace", str(repo)])
    assert check.exit_code == 0 and json.loads(check.output)["status"] == "succeeded"
    path = worktree_path(store.directory, "task_001")
    (path / "keep-user.txt").write_text("keep", encoding="utf-8")
    cleanup = CliRunner().invoke(cli.app, ["team", "cleanup", identifier, "--workspace", str(repo),
                                          "--delete-task-branches"])
    assert cleanup.exit_code == 0, (cleanup.exception, cleanup.output)
    assert (path / "keep-user.txt").read_text() == "keep"
    assert not worktree_path(store.directory, "task_002").exists()
    assert _git(repo, "rev-parse", state.integration_branch) == state.integration_commit
    assert _git(repo, "rev-parse", state.tasks["task_001"].branch) == state.tasks["task_001"].commit
    assert not _git(repo, "branch", "--list", state.tasks["task_002"].branch)


class _Actors:
    @staticmethod
    def safe(text):
        return text

    @staticmethod
    def inspect(_):
        pass

    async def review(self, _audit, _criteria, _diff, _report=""):
        return Review(accepted=True, findings="Accepted")


def test_conflict_and_test_failure_repaired_and_changed_commit_reconfirmed(repo):
    class Actors(_Actors):
        async def work(self, path, _audit, prompt, *, allowed_paths=None, lead=False):
            if allowed_paths is not None:
                assert lead
                assert allowed_paths == ["shared.txt"]
                assert "<<<<<<<" in (path / "shared.txt").read_text()
                (path / "shared.txt").write_text("left and right\n", encoding="utf-8")
            elif "最终测试失败" in prompt:
                assert "missing test marker" in prompt
                (path / "fixed.txt").write_text("done", encoding="utf-8")
            else:
                (path / "shared.txt").write_text(path.name + "\n", encoding="utf-8")
            return "done"

    async def run():
        git = await Git.open(repo)
        approvals = []

        def approve(commit, _stat, _command):
            approvals.append(commit)
            return True

        command = TestCommand(_command("from pathlib import Path; assert Path('fixed.txt').exists(), "
                                       "'missing test marker'"))
        team = TeamRun(git, await git.checkout(), Plan.model_validate(_plan((), ())), command, Actors(),
                       progress=lambda _: None, approve_test=approve)
        return await team.run(), approvals

    state, approvals = asyncio.run(run())
    assert state.status == "succeeded", state.reason
    assert len(approvals) == 2 and approvals[0] != approvals[1] == state.integration_commit
    assert _git(repo, "show", f"{state.integration_branch}:shared.txt") == "left and right"


def test_review_retries_once_and_failed_tasks_block_only_dependents(repo):
    class Actors(_Actors):
        def __init__(self):
            self.attempts = []

        async def work(self, path, _audit, _prompt, **_kwargs):
            self.attempts.append(path.name)
            (path / f"{path.name}.txt").write_text("work\n", encoding="utf-8")
            return "done"

        async def review(self, audit, criteria, diff, report=""):
            if criteria == "Check 1":
                return Review(accepted=False, findings="Unmet acceptance")
            return await super().review(audit, criteria, diff, report)

    async def run():
        git = await Git.open(repo)
        actors = Actors()
        team = TeamRun(git, await git.checkout(), Plan.model_validate(_plan((), (), ("task_001",))),
                       TestCommand(_command()), actors, progress=lambda _: None, approve_test=lambda *_: False)
        return await team.run(), actors.attempts

    result, attempts = asyncio.run(run())
    assert result.status == "failed"
    assert attempts.count("task_001") == 2
    assert attempts.count("task_002") == 1
    assert "task_003" not in attempts
    assert result.tasks["task_003"].status == "blocked"


def test_team_cancel_retains_manifest_and_worker_checkout(repo):
    async def run():
        ready = asyncio.Event()

        class Actors(_Actors):
            async def work(self, *_args, **_kwargs):
                ready.set()
                await asyncio.Future()

        git = await Git.open(repo)
        team = TeamRun(git, await git.checkout(), Plan.model_validate(_plan(())), TestCommand(_command()),
                       Actors(), progress=lambda _: None, approve_test=lambda *_: False)
        task = asyncio.create_task(team.run())
        await asyncio.wait_for(ready.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert team.store.load().status == "cancelled"
        assert worktree_path(team.store.directory, "task_001").exists()

    asyncio.run(run())


def test_repo_with_executable_filter_is_rejected(repo):
    _git(repo, "config", "filter.test.clean", "should-not-run")
    with pytest.raises(TeamError, match="过滤器"):
        asyncio.run(Git.open(repo))


def test_test_process_timeout_preserves_partial_logs(repo):
    result = asyncio.run(run_process(
        [sys.executable, "-I", "-c", "import time; print('started', flush=True); time.sleep(30)"],
        repo, {}, timeout=1, limit=1024,
    ))
    assert result.timed_out and result.code is None and b"started" in result.stdout


def test_refused_test_keeps_integration_awaiting_verification(repo):
    class Actors(_Actors):
        async def work(self, path, *_args, **_options):
            (path / "output.txt").write_text("ready\n", encoding="utf-8")
            return "done"

    async def run():
        git = await Git.open(repo)
        team = TeamRun(git, await git.checkout(), Plan.model_validate(_plan(())), TestCommand(_command()),
                       Actors(), progress=lambda _: None, approve_test=lambda *_: False)
        state = await team.run()
        assert state.status == "awaiting_verification" and state.integration_commit is not None
        assert state.test_log is None
        assert not worktree_path(team.store.directory, "test_1").exists()

    asyncio.run(run())

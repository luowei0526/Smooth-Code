import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from smooth_code.config import load_auth, load_settings
from smooth_code.llm.tokens import TokenCounter
from smooth_code.mcp.secrets import configured_secrets
from smooth_code.security.confirmation import terminal_text
from smooth_code.security.models import PermissionMode
from smooth_code.teams.actors import Actors, forbidden_path
from smooth_code.teams.git import Git
from smooth_code.teams.models import Plan, TeamState, attempt_name, task_branch, worktree_path
from smooth_code.teams.runner import TeamRun, TestCommand
from smooth_code.teams.store import TeamStore, checked_directory
from smooth_code.utils.exceptions import SmoothCodeError, TeamError
from smooth_code.utils.logger import configure_logging

team_commands = typer.Typer(no_args_is_help=True, help="计划、运行、查看和清理 Agent Teams。")
Workspace = Annotated[Path | None, typer.Option(help="Git 仓库根目录，默认为当前目录。")]


def _say(text: str, *, err: bool = False) -> None:
    typer.echo(terminal_text(text, multiline=True), err=err)


def _confirm(prompt: str) -> bool:
    return sys.stdin.isatty() and typer.confirm(prompt, default=False, err=True)


def _render_plan(plan: Plan, branch: str, base: str, command: list[str]) -> None:
    _say(f"基准 {branch} · {base}\n方案 {plan.approach}\n整合 {plan.integration}")
    ordered = plan.ordered()
    _say(f"团队共 {len(ordered)} 个成员，每个任务固定分配一名成员。")
    for index, task in enumerate(ordered, 1):
        dependencies = ", ".join(task.dependencies) or "无"
        _say(f"{task.task_id} → agent_{index} · 依赖 {dependencies}\n"
             f"  职责 {task.description}\n  验收 {task.acceptance_criteria}")
    _say("拓扑整合顺序 " + " → ".join(task.task_id for task in ordered))
    _say("最终测试 " + json.dumps(command, ensure_ascii=False))


def _approve_test(commit: str, changes: str, command: list[str]) -> bool:
    _say(f"待测试提交 {commit}\n{changes.rstrip()}\n命令 {json.dumps(command, ensure_ascii=False)}")
    return _confirm("测试会在本机执行该提交的项目代码。确认执行")


@team_commands.command("run")
def run_team(
    task: Annotated[str, typer.Argument(help="交付给团队的编码任务。")],
    test_command_json: Annotated[str, typer.Option("--test-command-json", help="测试程序及参数的 JSON 数组。")],
    workspace: Workspace = None,
) -> None:
    """确认计划后启动团队，交付独立整合分支。"""

    async def run() -> None:
        git = await Git.open(workspace or Path.cwd())
        checkout = await git.checkout()
        command = TestCommand(test_command_json)
        project = Path.cwd()
        settings = load_settings(project)
        configure_logging(settings.logging.level)
        auth = load_auth(project)
        actors = Actors(auth, settings, TokenCounter(project / "deepseek_v4_tokenizer" / "tokenizer.json"),
                        configured_secrets(auth))
        actors.inspect(json.dumps(command.argv, ensure_ascii=False))
        names = await git.names("ls-tree", "-z", "--name-only", checkout.commit, cwd=git.root)
        plan = await actors.plan(task, [name for name in names if not forbidden_path(name)][:150])
        _render_plan(plan, checkout.branch, checkout.commit, command.argv)
        if settings.permissions.mode is PermissionMode.PLAN:
            _say("Plan 权限模式已生成计划。")
            return
        if not _confirm("确认创建团队，并授权成员使用文件工具修改各自的独立工作树"):
            _say("计划未获确认。", err=True)
            return
        team = TeamRun(git, checkout, plan, command, actors, progress=_say, approve_test=_approve_test)
        state = await team.run()
        _say(f"团队 {state.team_id} · {state.status}\n"
             f"整合分支 {state.integration_branch}\n"
             f"记录目录 {team.store.directory}")
        if state.integration_commit:
            _say(f"整合提交 {state.integration_commit}")
        if state.test_log:
            _say(f"测试日志 {state.test_log}")
        if state.reason:
            _say(state.reason)
        if state.status == "failed":
            raise typer.Exit(1)

    _run_cli(run())


@team_commands.command("status")
def team_status(team_id: str, workspace: Workspace = None) -> None:
    """查看团队计划、当前进度和整合结果。"""

    async def run() -> None:
        git = await Git.open(workspace or Path.cwd())
        state = TeamStore(git.team_root, team_id).load()
        _say(json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2))

    _run_cli(run())


@team_commands.command("cleanup")
def cleanup_team(
    team_id: str, workspace: Workspace = None,
    delete_task_branches: Annotated[bool, typer.Option(help="一并删除已合入验收结果的任务分支。")] = False,
) -> None:
    """经确认后清理干净的工作树，保留整合分支和审计记录。"""

    async def run() -> None:
        git = await Git.open(workspace or Path.cwd())
        store = TeamStore(git.team_root, team_id)
        state = store.load()
        label = "及已合入的任务分支" if delete_task_branches else ""
        if not _confirm(f"确认清理 {state.team_id} 的干净工作树{label}"):
            return
        with store.lock():
            state = store.load()
            registered = await git.registrations()
            names = [attempt_name(task.task_id, attempt) for task in state.plan.ordered()
                     for attempt in range(1, state.tasks[task.task_id].attempt + 1)]
            names.extend(attempt_name("integration", attempt)
                         for attempt in range(1, max(1, state.integration_attempt) + 1))
            names.extend(f"test_{attempt}" for attempt in range(1, max(2, state.test_attempt) + 1))
            for name in names:
                directory = worktree_path(store.directory, name)
                if directory not in registered:
                    continue
                checked_directory(directory)
                expected = None if name.startswith("test_") else f"refs/heads/{task_branch(team_id, name)}"
                if registered[directory] != expected or await git.dirty(directory):
                    _say(f"保留 {name}，工作树存在改动或分支身份变化。", err=True)
                    continue
                try:
                    await git.call("worktree", "remove", str(directory))
                except TeamError:
                    _say(f"Git 无法安全清理 {name}，已保留。", err=True)
            if delete_task_branches:
                await _delete_branches(git, store, state)

    _run_cli(run())


async def _delete_branches(git: Git, store: TeamStore, state: TeamState) -> None:
    if state.status != "succeeded" or state.integration_commit is None:
        raise TeamError("仅可删除已通过整体验收的任务分支。")
    destination = await git.ref(state.integration_branch)
    if not await git.is_ancestor(state.integration_commit, destination):
        raise TeamError("整合分支已改变，已保留任务分支。")
    registered = set((await git.registrations()).values())
    for task in state.plan.tasks:
        branch = task_branch(store.id, task.task_id)
        commit = state.tasks[task.task_id].commit
        ref = f"refs/heads/{branch}"
        if ref in registered or commit is None:
            continue
        found = await git.call("show-ref", "--verify", "--quiet", ref, allow=(0, 1))
        if found.code == 0 and await git.ref(branch) == commit and await git.is_ancestor(commit, destination):
            await git.call("update-ref", "-d", ref, commit)


def _run_cli(operation) -> None:
    try:
        asyncio.run(operation)
    except KeyboardInterrupt:
        _say("团队操作已中断。", err=True)
        raise typer.Exit(130) from None
    except (SmoothCodeError, OSError, UnicodeError) as error:
        _say(str(error) if isinstance(error, SmoothCodeError) else "团队目录或 Git 操作失败。", err=True)
        raise typer.Exit(1) from None

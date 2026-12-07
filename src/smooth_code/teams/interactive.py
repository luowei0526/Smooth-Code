import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

from pydantic import Field

from smooth_code.config import load_auth, load_settings
from smooth_code.llm.tokens import TokenCounter
from smooth_code.mcp.secrets import configured_secrets
from smooth_code.security.models import Operation, PermissionMode, ToolAccess
from smooth_code.teams.actors import Actors, forbidden_path
from smooth_code.teams.git import Checkout, Git
from smooth_code.teams.models import TeamState, TestApproval, Text
from smooth_code.teams.runner import MessageArguments, TeamRun, TestCommand
from smooth_code.teams.store import TeamStore, checked_directory
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, make_tool
from smooth_code.utils.exceptions import SmoothCodeError, TeamError


class ProposalArguments(Arguments):
    task: Text
    test_command: Annotated[list[str], Field(min_length=1, max_length=64)] | None = None


class TeamArguments(Arguments):
    team_id: str


class SendArguments(TeamArguments, MessageArguments):
    pass


_FINISHED = ("denied", "succeeded")
_TEST_CONFIGS = ("pyproject.toml", "package.json", "Makefile", "Cargo.toml", "go.mod", "pytest.ini",
                 "tox.ini", "pom.xml", "build.gradle", "README.md")


class InteractiveTeams:
    def __init__(self, project: Path, workspace: Path, display: Callable[[str], None]) -> None:
        self.project = project
        self.workspace = workspace
        self.display = display
        self.changed = asyncio.Event()
        self._git: Git | None = None
        self._runs: dict[str, TeamRun] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._decisions: dict[str, asyncio.Future[bool]] = {}

    async def _repository(self) -> Git:
        if self._git is None:
            self._git = await Git.open(self.workspace, allow_subdirectory=True)
        return self._git

    def _actors(self) -> Actors:
        auth = load_auth(self.project)
        return Actors(auth, load_settings(self.project),
                      TokenCounter(self.project / "deepseek_v4_tokenizer" / "tokenizer.json"), configured_secrets(auth))

    def _store(self, team_id: str) -> TeamStore:
        assert self._git is not None
        return TeamStore(self._git.team_root, team_id)

    def _owned(self, team_id: str, session_id: str) -> TeamState:
        assert self._git is not None
        state = self._store(team_id).load()
        if state.session_id != session_id or state.repository != str(self._git.root):
            raise TeamError("该团队不属于当前工作区的所选会话。")
        return state

    def _states(self, session_id: str) -> list[TeamState]:
        if self._git is None or not self._git.team_root.exists():
            return []
        checked_directory(self._git.team_root)
        states = []
        for directory in self._git.team_root.glob("team_*"):
            try:
                states.append(self._owned(directory.name, session_id))
            except TeamError:
                continue
        return states

    async def attach(self) -> None:
        try:
            await self._repository()
        except TeamError:
            return
        self.changed.set()

    async def propose(self, session_id: str, mode: PermissionMode, args: ProposalArguments) -> dict:
        git = await self._repository()
        checkout = await git.checkout()
        for state in self._states(session_id):
            if state.status not in _FINISHED:
                return {"team_id": state.team_id, "status": state.status, "plan": state.plan.model_dump(mode="json")}
        actors = self._actors()
        paths = await git.names("ls-tree", "-z", "--name-only", checkout.commit, cwd=git.root)
        inventory = [name for name in paths if not forbidden_path(name)]
        if args.test_command is None:
            evidence = {}
            for name in _TEST_CONFIGS:
                if name not in inventory:
                    continue
                size = await git.text("cat-file", "-s", f"{checkout.commit}:{name}")
                if size.strip().isdigit() and int(size) <= 48_000:
                    text = await git.text("show", f"{checkout.commit}:{name}")
                    evidence[name] = actors.safe(text[:2500])
            suggestion = await actors.propose(args.task, inventory[:150], evidence)
            if suggestion.test_command is None:
                raise ToolInputError("team_test_command_needed", result="请用户提供测试程序和参数。")
            plan, argv = suggestion.plan, suggestion.test_command
        else:
            plan = await actors.plan(args.task, inventory[:150])
            argv = args.test_command
        command = TestCommand(json.dumps(argv, ensure_ascii=False))
        actors.inspect(json.dumps({"plan": plan.model_dump(mode="json"), "command": command.argv}, ensure_ascii=False))
        run = TeamRun(git, checkout, plan, command, actors, progress=self.display, approve_test=lambda *_: False,
                      session_id=session_id)
        state = run.state
        proposal = {"base": state.base, "branch": state.base_branch, "plan": plan.model_dump(mode="json"),
                    "members": {name: entry.assigned_agent for name, entry in state.tasks.items()},
                    "test_command": state.test_command}
        if mode is PermissionMode.PLAN:
            return {"status": "plan_only", **proposal}
        state.status = "proposed"
        run.store.initialize(state)
        self.display(json.dumps(proposal, ensure_ascii=False, indent=2))
        self.display(f"待确认团队 {state.team_id}\n/team approve {state.team_id}\n/team deny {state.team_id}")
        return {"status": state.status, "team_id": state.team_id, **proposal}

    def tools(self, session_id: str, mode: PermissionMode, *, automated: bool) -> tuple[Tool, ...]:
        async def propose(args: ProposalArguments):
            try:
                return await self.propose(session_id, mode, args)
            except SmoothCodeError as error:
                raise ToolInputError("team_proposal_failed", result=str(error)) from None

        async def status(args: TeamArguments):
            try:
                await self._repository()
                state = self._owned(args.team_id, session_id)
                return {"team_id": state.team_id, "status": state.status, "tasks": {
                    name: {"member": entry.assigned_agent, "status": entry.status, "commit": entry.commit}
                    for name, entry in state.tasks.items()
                }, "integration_branch": state.integration_branch, "integration_commit": state.integration_commit,
                    "test_exit_code": state.test_exit_code, "reason": state.reason}
            except TeamError as error:
                raise ToolInputError("team_status_unavailable", result=str(error)) from None

        async def send(args: SendArguments):
            try:
                await self._repository()
                state = self._owned(args.team_id, session_id)
                if state.status in ("proposed", "denied"):
                    raise TeamError("团队尚未获得批准。")
                if args.recipient == "lead" or not any(
                    entry.assigned_agent == args.recipient for entry in state.tasks.values()
                ):
                    raise ToolInputError("unknown_team_recipient")
                run = self._runs.get(args.team_id)
                if run is not None:
                    run.send("lead", args.recipient, args.text)
                else:
                    run = self._make_run(state)
                    with run.store.lock():
                        run.state = self._owned(args.team_id, session_id)
                        run.send("lead", args.recipient, args.text, schedule=False)
                    self._launch(run, run.reply_pending)
            except SmoothCodeError as error:
                raise ToolInputError("team_message_rejected", result=str(error)) from None
            return {"delivered": True}

        tools = [make_tool("TeamStatus", "查询当前会话所属团队及已确认的分工。", TeamArguments, status,
                           access=ToolAccess(Operation.PURE))]
        if mode is not PermissionMode.PLAN or automated:
            tools.append(make_tool("SendTeamMessage", "向已批准团队的固定队友发送消息。", SendArguments, send,
                                   access=ToolAccess(Operation.TEAM)))
        if not automated:
            tools.append(make_tool("ProposeTeam",
                                   "仅当本轮用户明确要求创建团队时提出编码团队方案。用户须在终端单独批准。"
                                   "测试命令使用参数数组，省略则按仓库线索建议。",
                                   ProposalArguments, propose, access=ToolAccess(Operation.TEAM)))
        return tuple(tools)

    def _make_run(self, state: TeamState) -> TeamRun:
        assert self._git is not None
        command = TestCommand(json.dumps(state.test_command, ensure_ascii=False))

        async def approve_test(commit: str, changes: str, argv: list[str]) -> bool:
            decision = asyncio.get_running_loop().create_future()
            self._decisions[state.team_id] = decision
            run.state.approval = TestApproval(commit=commit, changes=changes, command=argv)
            run.state.status = "awaiting_verification"
            run.notify(f"团队 {state.team_id} 等待确认最终测试，提交 {commit}。")
            self.display(f"待测试提交 {commit}\n{changes.rstrip()}\n命令 {json.dumps(argv, ensure_ascii=False)}"
                         f"\n/team approve {state.team_id}\n/team deny {state.team_id}")
            try:
                return await decision
            finally:
                self._decisions.pop(state.team_id, None)
                run.state.approval = None
                run.state.status = "running"
                run.store.save(run.state)

        run = TeamRun(self._git, Checkout(state.base_branch, state.base), state.plan, command, self._actors(),
                      progress=self.display, approve_test=approve_test, state=state, wake=self.changed.set)
        return run

    def _launch(self, run: TeamRun, operation: Callable[[], Awaitable]) -> None:
        team_id = run.state.team_id
        self._runs[team_id] = run

        async def execute():
            try:
                await operation()
            except (SmoothCodeError, OSError) as error:
                self.display(run.actors.safe(str(error)))
            except Exception:
                self.display(f"团队 {team_id} 执行异常，已保留现场。")
            finally:
                self._runs.pop(team_id, None)
                self._tasks.pop(team_id, None)
                self.changed.set()

        self._tasks[team_id] = asyncio.create_task(execute())

    async def command(self, session_id: str, args: list[str], mode: PermissionMode, *, terminal: bool) -> None:
        await self._repository()
        if not args or args == ["status"]:
            self.display(json.dumps([{"team_id": state.team_id, "status": state.status}
                                     for state in self._states(session_id)], ensure_ascii=False))
            return
        action, *values = args
        if len(values) != (2 if action == "retry" else 1):
            raise TeamError("请使用 /team status|approve|deny|resume ID 或 /team retry ID TASK_ID。")
        team_id = values[0]
        state = self._owned(team_id, session_id)
        if action == "status":
            self.display(state.model_dump_json(indent=2))
        elif action in ("approve", "deny", "resume", "retry"):
            if not terminal or mode is PermissionMode.PLAN:
                raise TeamError("此操作需要交互终端，且规划模式不允许执行团队任务。")
            decision = self._decisions.get(team_id)
            if action in ("approve", "deny") and decision is not None and not decision.done():
                decision.set_result(action == "approve")
                return
            if action in ("approve", "deny") and state.approval is not None and team_id not in self._tasks:
                raise TeamError(f"上次测试审批已失效。请使用 /team resume {team_id} 重新确认。")
            if team_id in self._tasks:
                raise TeamError("团队正在运行。")
            if action == "deny" and state.status == "proposed":
                store = self._store(team_id)
                with store.lock():
                    state = self._owned(team_id, session_id)
                    if state.status != "proposed":
                        raise TeamError("没有待确认的团队方案。")
                    state.status = "denied"
                    store.save(state)
                self.display(f"已拒绝团队方案 {team_id}")
                return
            if action == "deny" or (action == "approve" and state.status != "proposed"):
                raise TeamError("没有待确认的团队方案或测试。")
            run = self._make_run(state)
            if action == "resume" and state.status == "succeeded":
                self._launch(run, run.reply_pending)
                return
            self._launch(run, lambda: run.run(existing=True, start=action == "approve",
                                             retry=values[1] if action == "retry" else None))
        else:
            raise TeamError("未知的团队命令。")

    def next_events(self, session_id: str) -> tuple[str, int, list[str]] | None:
        for state in self._states(session_id):
            end = min(len(state.events), state.delivered_events + 20)
            if end > state.delivered_events:
                return state.team_id, end, state.events[state.delivered_events:end]
        return None

    def acknowledge(self, team_id: str, end: int, session_id: str) -> None:
        run = self._runs.get(team_id)
        if run is not None:
            run.state.delivered_events = max(run.state.delivered_events, end)
            run.store.save(run.state)
        else:
            store = self._store(team_id)
            with store.lock():
                state = self._owned(team_id, session_id)
                state.delivered_events = max(state.delivered_events, end)
                store.save(state)

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

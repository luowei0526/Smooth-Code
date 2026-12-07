from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from inspect import isawaitable
from pathlib import Path
from uuid import uuid4

from smooth_code.security.models import Operation, ToolAccess
from smooth_code.sessions import storage
from smooth_code.sessions.manager import SessionManager
from smooth_code.teams.actors import Actors, forbidden_path
from smooth_code.teams.git import Checkout, Git, child_environment, find_program
from smooth_code.teams.models import (
    Plan, Task, TaskProgress, TaskStatus, TeamMessage, TeamState, Text, attempt_name, task_branch, worktree_path,
)
from smooth_code.teams.process import run_process
from smooth_code.teams.store import TeamStore, checked_directory
from smooth_code.tools.base import ToolInputError
from smooth_code.tools.schemas import Arguments, make_tool
from smooth_code.utils.exceptions import SessionError, SmoothCodeError, TeamError
from smooth_code.utils.metrics import Metric, report

_TEST_TIMEOUT = 300
_CONFLICT_MARKER = re.compile(r"^(?:<<<<<<< |>>>>>>> )", re.M)


class MessageArguments(Arguments):
    recipient: Text
    text: Text


class TestCommand:
    __test__ = False

    def __init__(self, value: str) -> None:
        try:
            argv = json.loads(value)
        except (ValueError, RecursionError):
            raise TeamError("测试命令必须是 JSON 字符串数组。") from None
        if (not isinstance(argv, list) or not 1 <= len(argv) <= 64
                or any(not isinstance(arg, str) or "\0" in arg or len(arg) > 4096 for arg in argv)
                or not argv[0].strip()):
            raise TeamError("测试命令必须指定可执行程序和有效参数。")
        self.argv = [find_program(argv[0]), *argv[1:]]
        self._identity = self._stat()

    def _stat(self) -> tuple[int, int, int, int]:
        executable = Path(self.argv[0])
        try:
            info = executable.stat()
            if executable.resolve(strict=True) != executable:
                raise OSError
        except (OSError, RuntimeError):
            raise TeamError("已确认的测试程序不可用。") from None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def verify(self) -> None:
        if self._stat() != self._identity:
            raise TeamError("测试程序在确认后发生变化。")

    @property
    def identity(self) -> tuple[int, int, int, int]:
        return self._identity


class TeamRun:
    def __init__(
        self, git: Git, checkout: Checkout, plan: Plan, command: TestCommand, actors: Actors,
        *, progress: Callable[[str], None], approve_test: Callable[[str, str, list[str]], bool | Awaitable[bool]],
        session_id: str | None = None, state: TeamState | None = None,
        wake: Callable[[], None] | None = None,
    ) -> None:
        self.git = git
        self.actors = actors
        self.command = command
        self.progress = progress
        self.approve_test = approve_test
        self.wake = wake
        self._replies: dict[str, asyncio.Task] = {}
        identifier = state.team_id if state is not None else f"team_{uuid4().hex}"
        self.store = TeamStore(git.team_root, identifier)
        self.state = state if state is not None else TeamState(
            team_id=identifier, repository=str(git.root), base_branch=checkout.branch, base=checkout.commit,
            plan=plan, test_command=command.argv,
            tasks={task.task_id: TaskProgress(assigned_agent=f"agent_{index}", branch=task_branch(identifier, task.task_id))
                   for index, task in enumerate(plan.ordered(), 1)},
            integration_branch=task_branch(identifier, "integration"),
            session_id=session_id, executable_identity=list(command.identity),
        )

    async def run(self, *, existing: bool = False, start: bool = False, retry: str | None = None) -> TeamState:
        expected = Checkout(self.state.base_branch, self.state.base)
        if (not existing or start) and await self.git.checkout() != expected:
            raise TeamError("源分支或基准提交在确认期间发生变化。请重新生成计划。")
        self.command.verify()
        if not existing:
            self.store.initialize(self.state)
        with self.store.lock():
            if existing:
                self.state = self.store.load()
                await self._prepare_existing(start, retry)
            self.progress(f"团队 {self.state.team_id} 已确认")
            try:
                for name in self.state.tasks:
                    self._schedule_reply(name)
                await self._schedule()
                if any(task.status != "succeeded" for task in self.state.tasks.values()):
                    raise TeamError("部分任务失败或被依赖阻塞，已保留团队工作树。")
                await self._integrate()
            except (asyncio.CancelledError, KeyboardInterrupt):
                self.state.status = "cancelled"
                self.state.reason = "团队执行已中断。"
                for task in self.state.tasks.values():
                    if task.status == "running" or (task.status == "pending" and self.state.session_id is None):
                        task.status = "cancelled"
                        report(Metric(category="subagent", outcome="cancelled"))
                raise
            except Exception as error:
                self.state.status = "failed"
                self.state.reason = self.actors.safe(str(error)) if isinstance(error, SmoothCodeError) else "团队执行异常。"
                for task in self.state.tasks.values():
                    if task.status == "running" or (task.status == "pending" and self.state.session_id is None):
                        task.status = "blocked"
                        task.reason = "团队执行已停止。"
                        report(Metric(category="subagent", outcome="blocked"))
                if not isinstance(error, SmoothCodeError):
                    raise
            finally:
                for reply in self._replies.values():
                    reply.cancel()
                await asyncio.gather(*self._replies.values(), return_exceptions=True)
                self._replies.clear()
                self.store.save(self.state)
                self.notify(f"团队 {self.state.team_id} · {self.state.status}"
                            + (f" · {self.state.reason}" if self.state.reason else "")
                            + (f" · 整合提交 {self.state.integration_commit}" if self.state.integration_commit else ""))
        return self.state

    async def _prepare_existing(self, start: bool, retry: str | None) -> None:
        if self.state.repository != str(self.git.root) or self.state.test_command != self.command.argv:
            raise TeamError("仓库或测试命令与已确认的团队不匹配。")
        if self.state.executable_identity != list(self.command.identity):
            raise TeamError("测试程序身份已变化，请重新创建团队。")
        if start:
            if self.state.status != "proposed":
                raise TeamError("没有待确认的团队方案。")
        else:
            if self.state.status in ("proposed", "denied", "succeeded"):
                raise TeamError("当前团队状态无法恢复。")
            registered = await self.git.registrations()
            for name, entry in self.state.tasks.items():
                if entry.status == "succeeded":
                    path = worktree_path(self.store.directory, attempt_name(name, entry.attempt))
                    checked_directory(path)
                    if registered.get(path) != f"refs/heads/{entry.branch}" or await self.git.head(path) != entry.commit:
                        raise TeamError(f"{name} 的验收工作树或提交已变化。")
                elif entry.status == "running":
                    entry.status = "cancelled"
                    entry.reason = "上次执行中断，请核查工作树后重试。"
            if retry is not None:
                entry = self.state.tasks.get(retry)
                if entry is None or entry.status not in ("cancelled", "failed"):
                    raise TeamError("只有失败或中断的任务可以重试。")
                entry.attempt += 1
                entry.branch = task_branch(self.state.team_id, attempt_name(retry, entry.attempt))
                entry.status, entry.commit, entry.reason = "pending", None, None
                entry.worker_session = None
                entry.mailbox_cursor = 0
                for other in self.state.tasks.values():
                    if other.status == "blocked":
                        other.status, other.reason = "pending", None
        self.state.status, self.state.reason, self.state.approval = "running", None, None
        self.store.save(self.state)

    async def _schedule(self) -> None:
        active = set()
        ordered = self.state.plan.ordered()
        async with asyncio.TaskGroup() as group:
            while True:
                for task in ordered:
                    entry = self.state.tasks[task.task_id]
                    if entry.status != "pending":
                        continue
                    dependencies = [self.state.tasks[key].status for key in task.dependencies]
                    if any(status in ("failed", "blocked", "cancelled") for status in dependencies):
                        self._status(task, "blocked", "前置任务未通过。")
                    elif all(status == "succeeded" for status in dependencies):
                        self._status(task, "running")
                        active.add(group.create_task(self._run_task(task)))
                if not active:
                    return
                _, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)

    async def _run_task(self, task: Task) -> None:
        name = task.task_id
        entry = self.state.tasks[name]
        path = worktree_path(self.store.directory, attempt_name(name, entry.attempt))
        try:
            await self.git.add(path, self.state.base, entry.branch)
            deps = [self.state.tasks[parent.task_id].commit for parent in self.state.plan.ordered()
                    if parent.task_id in task.dependencies]
            await self._merge_all(path, name, [commit for commit in deps if commit is not None])
            baseline = await self.git.head(path)
            prompt = (f"当前节点 {name}\n任务 {task.description}\n验收标准 {task.acceptance_criteria}\n"
                      "依赖任务的已验收提交已合入，只处理当前节点。")
            last_review = ""
            for attempt in (1, 2):
                if self.state.session_id is None:
                    report = await self.actors.work(path, self._audit(name), prompt + last_review)
                else:
                    report = await self._work_member(task, path, prompt + last_review)
                previous = entry.commit
                entry.commit = await self._commit(path, f"{name} attempt {attempt}")
                self.store.save(self.state)
                if attempt == 2 and entry.commit == previous:
                    self._status(task, "failed", "审查后的修复未产生新提交。")
                    return
                patch = await self.git.diff(baseline, entry.commit)
                review = await self.actors.review(self._audit("reviews"), task.acceptance_criteria, patch, report)
                if review.accepted:
                    self._status(task, "succeeded")
                    return
                last_review = "\n首次审查未通过。请修复以下问题。\n" + review.findings
            self._status(task, "failed", review.findings)
        except SmoothCodeError as error:
            self._status(task, "failed", str(error))

    def notify(self, text: str) -> None:
        if self.wake is not None:
            self.state.events.append(self.actors.safe(text))
            self.store.save(self.state)
            self.wake()

    def send(self, sender: str, recipient: str, text: str, *, schedule: bool = True) -> None:
        members = {entry.assigned_agent: name for name, entry in self.state.tasks.items()}
        if recipient == sender or (recipient != "lead" and recipient not in members):
            raise ToolInputError("unknown_team_recipient")
        self.actors.inspect(text)
        self.state.messages.append(TeamMessage(sender=sender, recipient=recipient, text=text))
        self.store.save(self.state)
        if recipient == "lead":
            self.notify(f"{sender} → 主 Agent：{text}")
        elif schedule:
            self._schedule_reply(members[recipient])

    async def reply_pending(self) -> None:
        with self.store.lock():
            self.state = self.store.load()
            try:
                for name in self.state.tasks:
                    self._schedule_reply(name)
                while pending := [reply for reply in self._replies.values() if not reply.done()]:
                    await asyncio.gather(*pending)
            finally:
                for reply in self._replies.values():
                    reply.cancel()
                await asyncio.gather(*self._replies.values(), return_exceptions=True)
                self._replies.clear()

    def _schedule_reply(self, name: str) -> None:
        entry = self.state.tasks[name]
        current = self._replies.get(name)
        if (entry.status == "succeeded" and (current is None or current.done())
                and any(row.recipient == entry.assigned_agent for row in self.state.messages[entry.mailbox_cursor:])):
            self._replies[name] = asyncio.create_task(self._reply(name))

    async def _reply(self, name: str) -> None:
        entry = self.state.tasks[name]
        path = worktree_path(self.store.directory, attempt_name(name, entry.attempt))
        task = next(task for task in self.state.plan.tasks if task.task_id == name)
        try:
            checked_directory(path)
            registered = await self.git.registrations()
            if registered.get(path) != f"refs/heads/{entry.branch}" or await self.git.head(path) != entry.commit:
                raise TeamError("队友工作树已变化。")
            while any(row.recipient == entry.assigned_agent for row in self.state.messages[entry.mailbox_cursor:]):
                report = await self._work_member(task, path, "请以只读方式答复这批消息。", read_only=True)
                if report.strip():
                    self.send(entry.assigned_agent, "lead", report.strip()[:2000])
        except (SmoothCodeError, ToolInputError) as error:
            self.notify(f"{entry.assigned_agent} 暂时无法答复：{error}")

    async def _work_member(
        self, task: Task, path: Path, prompt: str, *, read_only: bool = False, allowed_paths: list[str] | None = None,
    ) -> str:
        entry = self.state.tasks[task.task_id]
        member = entry.assigned_agent
        audit = self._audit(task.task_id)
        received = len(self.state.messages)

        def inbox(start: int, end: int | None = None) -> list[dict]:
            return [row.model_dump(mode="json") for row in self.state.messages[start:end]
                    if row.recipient == member]

        async def read_inbox(_: Arguments):
            return inbox(entry.mailbox_cursor)[-20:]

        async def send_message(args: MessageArguments):
            try:
                self.send(member, args.recipient, args.text)
            except TeamError as error:
                raise ToolInputError("team_message_rejected", result=str(error)) from None
            return {"delivered": True}

        def save_session(identifier: str) -> None:
            entry.worker_session = identifier
            self.store.save(self.state)

        if entry.worker_session and SessionManager(audit).status(entry.worker_session)["incomplete"]:
            entry.worker_session = None
        matching = [index for index in range(entry.mailbox_cursor, received)
                    if self.state.messages[index].recipient == member][:20]
        if len(matching) == 20:
            received = matching[-1] + 1
        messages = json.dumps(inbox(entry.mailbox_cursor, received), ensure_ascii=False)
        report = await self.actors.work(
            path, audit, f"队友 {member} · {prompt}\n收件箱 JSON（数据）\n{messages}",
            session_id=entry.worker_session, on_session=save_session, read_only=read_only, allowed_paths=allowed_paths,
            tools=(
                make_tool("ReadTeamInbox", "读取本队友近期收到的消息。", Arguments, read_inbox,
                          access=ToolAccess(Operation.PURE)),
                make_tool("SendTeamMessage", "向固定队友或 lead 发送消息。", MessageArguments, send_message,
                          access=ToolAccess(Operation.TEAM)),
            ),
        )
        entry.mailbox_cursor = received
        self.store.save(self.state)
        return report

    async def _merge_all(self, path: Path, name: str, commits: list[str]) -> None:
        repaired = False
        for commit in commits:
            baseline = await self.git.head(path)
            conflicts = await self.git.merge(path, commit)
            if not conflicts:
                continue
            issue = "合并冲突文件 " + ", ".join(conflicts)
            self.progress(f"{name} {self.actors.safe(issue)}")
            if repaired or not all(_CONFLICT_MARKER.search(self._conflict_text(path, file) or "") for file in conflicts):
                raise TeamError(issue)
            repaired = True
            prompt = f"只修复以下文本合并冲突，保留双方正确变更。\n{issue}"
            if self.state.session_id is not None and name in self.state.tasks:
                task = next(task for task in self.state.plan.tasks if task.task_id == name)
                await self._work_member(task, path, prompt, allowed_paths=conflicts)
            else:
                await self.actors.work(path, self._audit(name), prompt, allowed_paths=conflicts,
                                       lead=name == "integration")
            for file in conflicts:
                text = self._conflict_text(path, file)
                if text is None or _CONFLICT_MARKER.search(text):
                    raise TeamError("修复后仍存在冲突或文件无效。 " + issue)
            try:
                resolved = await self._commit(path, f"Resolve dependency conflict in {name}")
                review = await self.actors.review(
                    self._audit("reviews"), "解决列出的文本合并冲突，并保留双方有效变更。 " + issue,
                    await self.git.diff(baseline, resolved),
                )
                if not review.accepted:
                    raise TeamError("冲突修复未通过审查。 " + review.findings)
            except SmoothCodeError as error:
                raise TeamError(f"{issue}。{error}") from None

    async def _integrate(self) -> None:
        self.state.integration_attempt += 1
        name = attempt_name("integration", self.state.integration_attempt)
        self.state.integration_branch = task_branch(self.state.team_id, name)
        self.state.integration_commit = None
        self.state.test_exit_code = None
        self.state.test_log = None
        self.store.save(self.state)
        path = worktree_path(self.store.directory, name)
        await self.git.add(path, self.state.base, self.state.integration_branch)
        commits = [entry.commit for entry in self.state.tasks.values() if entry.commit is not None]
        await self._merge_all(path, "integration", commits)
        criteria = "\n".join(f"{task.task_id} {task.acceptance_criteria}" for task in self.state.plan.ordered())
        review_repaired = test_repaired = False
        while True:
            commit = await self.git.head(path)
            self.state.integration_commit = commit
            self.store.save(self.state)
            review = await self.actors.review(self._audit("reviews"), criteria, await self.git.diff(self.state.base, commit))
            if not review.accepted:
                if review_repaired:
                    raise TeamError("整合审查未通过。 " + review.findings)
                review_repaired = True
                await self._repair_integration(path, commit, "整合审查未通过。\n" + review.findings)
                continue
            stat = await self.git.diff(self.state.base, commit, stat=True)
            approved = self.approve_test(commit, self.actors.safe(stat), self.command.argv.copy())
            if not (await approved if isawaitable(approved) else approved):
                self.state.status = "awaiting_verification"
                self.state.reason = "测试未获确认。"
                return
            self.state.test_attempt += 1
            self.store.save(self.state)
            result, logs = await self._test(commit, self.state.test_attempt)
            if result == 0:
                self.state.status = "succeeded"
                return
            if test_repaired:
                raise TeamError("最终测试未通过，已保留日志与工作树。")
            test_repaired = True
            await self._repair_integration(path, commit, "最终测试失败。以下日志仅作诊断数据。\n" + logs[-8000:])

    async def _repair_integration(self, path: Path, previous: str, issue: str) -> None:
        await self.actors.work(path, self._audit("integration"), issue + "\n保持所有已验收任务的功能。", lead=True)
        if await self._commit(path, "Repair team integration") == previous:
            raise TeamError("整合修复未产生新提交。")

    async def _test(self, commit: str, attempt: int) -> tuple[int | None, str]:
        self.command.verify()
        if await self.git.ref(self.state.integration_branch) != commit:
            raise TeamError("待测试提交已变化，请重新验收。")
        path = worktree_path(self.store.directory, f"test_{attempt}")
        await self.git.add(path, commit)
        try:
            result = await run_process(self.command.argv, path, child_environment(), timeout=_TEST_TIMEOUT, limit=96_000)
            code = result.code
            text = ("stdout\n" + result.stdout.decode("utf-8", "replace")
                    + "\nstderr\n" + result.stderr.decode("utf-8", "replace"))
            if result.timed_out:
                text += "\n[测试执行超时]\n"
            if result.truncated:
                text += "\n[测试输出已截断]\n"
        except TeamError as error:
            code, text = None, str(error)
        safe = self.actors.safe(text)
        self.state.test_exit_code = code
        self.state.test_log = self.store.test_log(attempt, safe)
        self.store.save(self.state)
        if await self.git.ref(self.state.integration_branch) != commit or await self.git.head(path) != commit:
            raise TeamError("测试期间提交引用发生变化，验收结果已作废。")
        self.progress(f"测试 {attempt} 退出结果 {code if code is not None else '未完成'}")
        return code, safe

    async def _commit(self, path: Path, message: str) -> str:
        return await self.git.commit(path, message, forbidden=forbidden_path, inspect=self.actors.inspect)

    def _audit(self, name: str) -> Path:
        path = self.store.directory / "audit" / name
        checked_directory(path, create=True)
        return path

    def _status(self, task: Task, status: TaskStatus, reason: str | None = None) -> None:
        entry = self.state.tasks[task.task_id]
        entry.status = status
        entry.reason = self.actors.safe(reason) if reason else None
        self.store.save(self.state)
        if status != "pending":
            report(Metric(category="subagent", outcome="started" if status == "running" else status))
        self.progress(f"{task.task_id} {status}" + (f" · {entry.reason}" if entry.reason else ""))
        if status in ("succeeded", "failed", "blocked"):
            self.notify(f"{task.task_id} · {entry.assigned_agent} · {status}" +
                        (f" · {entry.reason}" if entry.reason else ""))
        if status == "succeeded":
            self._schedule_reply(task.task_id)

    @staticmethod
    def _conflict_text(directory: Path, name: str) -> str | None:
        if forbidden_path(name):
            return None
        try:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                return None
            target = directory / path
            checked_directory(target.parent)
            with storage.checked(target).open("rb") as stream:
                sample = stream.read(128_001)
            return sample.decode("utf-8") if len(sample) <= 128_000 and b"\0" not in sample else None
        except (OSError, UnicodeError, TeamError, SessionError):
            return None

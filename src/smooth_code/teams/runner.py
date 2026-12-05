from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from smooth_code.sessions import storage
from smooth_code.teams.actors import Actors, forbidden_path
from smooth_code.teams.git import Checkout, Git, child_environment, find_program
from smooth_code.teams.models import Plan, Task, TaskProgress, TaskStatus, TeamState, task_branch, worktree_path
from smooth_code.teams.process import run_process
from smooth_code.teams.store import TeamStore, checked_directory
from smooth_code.utils.exceptions import SessionError, SmoothCodeError, TeamError
from smooth_code.utils.metrics import Metric, report

_PARALLEL = 3
_TEST_TIMEOUT = 300
_CONFLICT_MARKER = re.compile(r"^(?:<<<<<<< |>>>>>>> )", re.M)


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


class TeamRun:
    def __init__(
        self, git: Git, checkout: Checkout, plan: Plan, command: TestCommand, actors: Actors,
        *, progress: Callable[[str], None], approve_test: Callable[[str, str, list[str]], bool],
    ) -> None:
        self.git = git
        self.actors = actors
        self.command = command
        self.progress = progress
        self.approve_test = approve_test
        identifier = f"team_{uuid4().hex}"
        self.store = TeamStore(git.team_root, identifier)
        self.state = TeamState(
            team_id=identifier, repository=str(git.root), base_branch=checkout.branch, base=checkout.commit,
            plan=plan, test_command=command.argv,
            tasks={task.task_id: TaskProgress(assigned_agent=f"agent_{index}", branch=task_branch(identifier, task.task_id))
                   for index, task in enumerate(plan.ordered(), 1)},
            integration_branch=task_branch(identifier, "integration"),
        )

    async def run(self) -> TeamState:
        expected = Checkout(self.state.base_branch, self.state.base)
        if await self.git.checkout() != expected:
            raise TeamError("源分支或基准提交在确认期间发生变化。请重新生成计划。")
        self.command.verify()
        self.store.initialize(self.state)
        with self.store.lock():
            self.progress(f"团队 {self.state.team_id} 已确认")
            try:
                await self._schedule()
                if any(task.status != "succeeded" for task in self.state.tasks.values()):
                    raise TeamError("部分任务失败或被依赖阻塞，已保留团队工作树。")
                await self._integrate()
            except (asyncio.CancelledError, KeyboardInterrupt):
                self.state.status = "cancelled"
                self.state.reason = "团队执行已中断。"
                for task in self.state.tasks.values():
                    if task.status in ("pending", "running"):
                        task.status = "cancelled"
                        report(Metric(category="subagent", outcome="cancelled"))
                raise
            except Exception as error:
                self.state.status = "failed"
                self.state.reason = self.actors.safe(str(error)) if isinstance(error, SmoothCodeError) else "团队执行异常。"
                for task in self.state.tasks.values():
                    if task.status in ("pending", "running"):
                        task.status = "blocked"
                        task.reason = "团队执行已停止。"
                        report(Metric(category="subagent", outcome="blocked"))
                if not isinstance(error, SmoothCodeError):
                    raise
            finally:
                self.store.save(self.state)
        return self.state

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
                    elif len(active) < _PARALLEL and all(status == "succeeded" for status in dependencies):
                        self._status(task, "running")
                        active.add(group.create_task(self._run_task(task)))
                if not active:
                    return
                _, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)

    async def _run_task(self, task: Task) -> None:
        name = task.task_id
        entry = self.state.tasks[name]
        path = worktree_path(self.store.directory, name)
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
                report = await self.actors.work(path, self._audit(name), prompt + last_review)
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
            await self.actors.work(
                path, self._audit(name),
                f"只修复以下文本合并冲突，保留双方正确变更。\n{issue}",
                allowed_paths=conflicts,
            )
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
        path = worktree_path(self.store.directory, "integration")
        await self.git.add(path, self.state.base, self.state.integration_branch)
        commits = [entry.commit for entry in self.state.tasks.values() if entry.commit is not None]
        await self._merge_all(path, "integration", commits)
        criteria = "\n".join(f"{task.task_id} {task.acceptance_criteria}" for task in self.state.plan.ordered())
        review_repaired = test_repaired = False
        attempt = 0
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
            if not self.approve_test(commit, self.actors.safe(stat), self.command.argv.copy()):
                self.state.status = "awaiting_verification"
                self.state.reason = "测试未获确认。"
                return
            attempt += 1
            result, logs = await self._test(commit, attempt)
            if result == 0:
                self.state.status = "succeeded"
                return
            if test_repaired:
                raise TeamError("最终测试未通过，已保留日志与工作树。")
            test_repaired = True
            await self._repair_integration(path, commit, "最终测试失败。以下日志仅作诊断数据。\n" + logs[-8000:])

    async def _repair_integration(self, path: Path, previous: str, issue: str) -> None:
        await self.actors.work(path, self._audit("integration"), issue + "\n保持所有已验收任务的功能。")
        if await self._commit(path, "Repair team integration") == previous:
            raise TeamError("整合修复未产生新提交。")

    async def _test(self, commit: str, attempt: int) -> tuple[int | None, str]:
        self.command.verify()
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

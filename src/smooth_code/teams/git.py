from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from smooth_code.teams.process import ProcessResult, run_process
from smooth_code.teams.store import checked_directory
from smooth_code.utils.exceptions import TeamError

_CAPTURE_LIMIT = 256_000
_ENV_NAMES = ("PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR", "COMSPEC", "PATHEXT")
_OBJECT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_UNSAFE_CONFIG = re.compile(
    r"^(?:filter\.|merge\..*\.driver$|include\.|includeif\.|core\.(?:worktree|sshcommand)$)", re.I,
)
_CHECKOUT_CONFIG = {
    "core.autocrlf": {"true", "false", "input"}, "core.eol": {"lf", "crlf", "native"},
    "core.safecrlf": {"true", "false", "warn"}, "core.filemode": {"true", "false"},
    "core.ignorecase": {"true", "false"}, "core.symlinks": {"true", "false"},
}


def child_environment() -> dict[str, str]:
    return {name: os.environ[name] for name in _ENV_NAMES if name in os.environ}


def find_program(name: str) -> str:
    located = shutil.which(name)
    if not located:
        raise TeamError("找不到指定的可执行程序。")
    try:
        program = Path(located).resolve(strict=True)
    except OSError:
        raise TeamError("无法解析指定的可执行程序。") from None
    if not program.is_file() or (os.name == "nt" and program.suffix.casefold() != ".exe"):
        raise TeamError("测试命令需要直接可执行的程序。Windows 需要 .exe。")
    return str(program)


@dataclass(frozen=True)
class Checkout:
    branch: str
    commit: str


class Git:
    def __init__(self, root: Path, executable: str, primary: Path, common: Path) -> None:
        self.root = root
        self._executable = executable
        self._checkout_settings: list[str] = []
        key = hashlib.sha256(os.path.normcase(str(common)).encode()).hexdigest()[:24]
        self.team_root = primary.parent / ".smooth-code-worktrees" / key

    @classmethod
    async def open(cls, workspace: Path, *, allow_subdirectory: bool = False) -> Git:
        try:
            workspace = workspace.resolve(strict=True)
        except (OSError, RuntimeError):
            raise TeamError("Git 工作区不可访问。") from None
        if not workspace.is_dir():
            raise TeamError("Git 工作区必须是目录。")
        executable = find_program("git")
        initial = cls(workspace, executable, workspace, workspace)
        try:
            root = Path((await initial.text("rev-parse", "--show-toplevel")).strip()).resolve()
        except TeamError as error:
            if allow_subdirectory:
                raise TeamError("组队需要在 Git 工作区内启动。") from error
            raise
        if root != workspace and not allow_subdirectory:
            raise TeamError("团队工作区必须是 Git 仓库根目录。")
        common = Path((await initial.text("rev-parse", "--path-format=absolute", "--git-common-dir")).strip()).resolve()
        registrations = await initial.registrations()
        if not registrations:
            raise TeamError("找不到 Git 主工作树。")
        primary = next(iter(registrations))
        git = cls(root, executable, primary, common)
        await git.check_config()
        await git._read_checkout_settings()
        return git

    async def _read_checkout_settings(self) -> None:
        # Preserve ordinary checkout normalization while leaving executable Git configuration disabled.
        environment = child_environment() | {
            key: os.environ[key] for key in ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "XDG_CONFIG_HOME")
            if key in os.environ
        }
        pattern = r"^core\.(autocrlf|eol|safecrlf|filemode|ignorecase|symlinks)$"
        config = await run_process([self._executable, "--no-pager", "config", "--null", "--get-regexp", pattern],
                                   self.root, environment, timeout=15, limit=8192)
        if config.code not in (0, 1) or config.truncated:
            raise TeamError("无法读取 Git checkout 配置。")
        for item in config.stdout.decode("utf-8", "replace").split("\0"):
            key, _, value = item.partition("\n")
            value = value.casefold()
            if value in _CHECKOUT_CONFIG.get(key, ()):
                self._checkout_settings.append(f"{key}={value}")

    async def check_config(self, cwd: Path | None = None) -> None:
        result = await self.call("config", "--name-only", "-z", "--list", "--no-includes", cwd=cwd)
        if any(_UNSAFE_CONFIG.search(key) for key in result.stdout.decode("utf-8", "replace").split("\0")):
            raise TeamError("团队执行需要停用仓库的外部 Git 过滤器、合并驱动或配置包含项。")

    async def checkout(self) -> Checkout:
        await self.check_config()
        branch = (await self.text("symbolic-ref", "HEAD")).strip()
        commit = await self.head(self.root)
        if not branch.startswith("refs/heads/"):
            raise TeamError("团队需要从本地已提交的分支启动。")
        if await self.dirty(self.root):
            raise TeamError("源工作区含未提交改动，已停止创建团队。")
        for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
            path = Path((await self.text("rev-parse", "--path-format=absolute", "--git-path", marker)).strip())
            if path.exists():
                raise TeamError("请先结束源工作区正在进行的 Git 操作。")
        return Checkout(branch, commit)

    async def dirty(self, cwd: Path) -> bool:
        result = await self.call("status", "--porcelain=v1", "-z", "--untracked-files=all",
                                 "--ignore-submodules=none", cwd=cwd)
        return bool(result.stdout)

    async def registrations(self) -> dict[Path, str | None]:
        result = await self.call("worktree", "list", "--porcelain", "-z")
        worktrees = {}
        for block in result.stdout.decode("utf-8", "strict").split("\0\0"):
            fields = block.split("\0")
            if fields[0].startswith("worktree "):
                branch = next((s.removeprefix("branch ") for s in fields if s.startswith("branch ")), None)
                worktrees[Path(fields[0].removeprefix("worktree ")).resolve()] = branch
        return worktrees

    async def add(self, path: Path, commit: str, branch: str | None = None) -> None:
        await self.check_config()
        checked_directory(path.parent)
        _check_sha(commit)
        args = ("-b", branch) if branch is not None else ("--detach",)
        await self.call("worktree", "add", *args, str(path), commit)

    async def head(self, cwd: Path) -> str:
        return _check_sha((await self.text("rev-parse", "--verify", "HEAD", cwd=cwd)).strip())

    async def ref(self, branch: str) -> str:
        return _check_sha((await self.text("rev-parse", "--verify", f"refs/heads/{branch}")).strip())

    async def merge(self, path: Path, commit: str) -> list[str]:
        await self.check_config(path)
        result = await self.call("merge", "--no-ff", "--no-edit", _check_sha(commit), cwd=path, allow=(0, 1))
        if result.code == 0:
            return []
        conflicts = await self.names("diff", "--name-only", "--diff-filter=U", "-z", cwd=path)
        if not conflicts:
            raise TeamError("Git 合并失败。")
        return conflicts

    async def names(self, *args: str, cwd: Path) -> list[str]:
        result = await self.call(*args, cwd=cwd)
        return [name for name in result.stdout.decode("utf-8", "strict").split("\0") if name]

    async def commit(
        self, cwd: Path, message: str, *, forbidden: Callable[[str], bool], inspect: Callable[[str], None],
    ) -> str:
        await self.check_config(cwd)
        await self.call("add", "-A", "--", ".", cwd=cwd)
        paths = await self.names("diff", "--cached", "--name-only", "--no-renames", "-z", cwd=cwd)
        if any(forbidden(path) for path in paths):
            raise TeamError("提交包含受保护路径。")
        raw = await self.text("diff", "--cached", "--raw", "--no-renames", cwd=cwd)
        if any(fields[0] in (":120000", ":160000") or fields[1] in ("120000", "160000")
               for line in raw.splitlines() if len(fields := line.split()) >= 2):
            raise TeamError("团队提交不能变更符号链接或子模块入口。")
        await self.call("diff", "--cached", "--check", "--no-ext-diff", "--no-textconv", cwd=cwd)
        inspect(await self.text("diff", "--cached", "--no-ext-diff", "--no-textconv", cwd=cwd))
        if paths or (await self.call("rev-parse", "--verify", "-q", "MERGE_HEAD", cwd=cwd, allow=(0, 1))).code == 0:
            await self.call("commit", "-m", message, cwd=cwd)
        return await self.head(cwd)

    async def diff(self, before: str, after: str, *, stat: bool = False) -> str:
        return await self.text("diff", "--stat" if stat else "--patch", "--no-ext-diff", "--no-textconv",
                               _check_sha(before), _check_sha(after), "--")

    async def is_ancestor(self, before: str, after: str) -> bool:
        result = await self.call("merge-base", "--is-ancestor", _check_sha(before), _check_sha(after), allow=(0, 1))
        return result.code == 0

    async def text(self, *args: str, cwd: Path | None = None) -> str:
        return (await self.call(*args, cwd=cwd)).stdout.decode("utf-8", "replace")

    async def call(self, *args: str, cwd: Path | None = None, allow: tuple[int, ...] = (0,)) -> ProcessResult:
        env = child_environment() | {
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1", "LC_ALL": "C",
        }
        settings = ("core.hooksPath=" + os.devnull, "core.fsmonitor=false", "commit.gpgsign=false",
                    "merge.gpgsign=false", "submodule.recurse=false", "rerere.enabled=false", "color.ui=false",
                    "user.name=Smooth Code", "user.email=smooth-code@localhost")
        options = [flag for item in (*settings, *self._checkout_settings) for flag in ("-c", item)]
        result = await run_process([self._executable, "--no-pager", *options, *args], cwd or self.root, env,
                                   timeout=60, limit=_CAPTURE_LIMIT)
        if result.timed_out:
            raise TeamError(f"Git {args[0]} 执行超时。")
        if result.truncated:
            raise TeamError(f"Git {args[0]} 输出超过限制。")
        if result.code not in allow:
            raise TeamError(f"Git {args[0]} 失败（退出码 {result.code}）。")
        return result


def _check_sha(commit: str) -> str:
    if not _OBJECT_ID.fullmatch(commit):
        raise TeamError("Git 提交 ID 无效。")
    return commit

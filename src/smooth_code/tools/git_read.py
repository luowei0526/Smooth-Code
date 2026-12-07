from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from smooth_code.security.command_guard import resolve_command
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.processes import capture_process

_GIT_LIMIT = 512 * 1024


class GitPath(Arguments):
    path: RelativePath = "."


class GitDiffArguments(GitPath):
    scope: Literal["worktree", "staged"] = "worktree"


class GitReadTools:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def tools(self) -> tuple[Tool, Tool]:
        access = ToolAccess(Operation.READ, "path", parallel_safe=True, allow_external_path=True)
        return (
            make_tool("GitStatus", "Inspect local staged, unstaged and untracked changes at the selected path.",
                      GitPath, self.status, access=access),
            make_tool("GitDiff", "Inspect local diffs at the selected path. Use scope staged to inspect the index.",
                      GitDiffArguments, self.diff, access=access),
        )

    async def _repo(self, path: str) -> tuple[Path, Path, str]:
        target = self.workspace.path(path)
        cwd = target if target.is_dir() else target.parent
        while not cwd.is_dir() and cwd != self.workspace.root and cwd.parent != cwd:
            cwd = cwd.parent
        try:
            git = resolve_command("git", [], cwd, frozenset())
        except ToolInputError:
            raise ToolInputError("git_unavailable") from None
        raw, _ = await _run_git(git, cwd, ["rev-parse", "--show-toplevel"], not_repo=True)
        try:
            root = Path(os.fsdecode(raw.rstrip(b"\r\n"))).resolve(strict=True)
            selected = target.relative_to(root).as_posix()
        except (OSError, ValueError):
            raise ToolInputError("git_not_repository") from None
        return git, root, selected

    def _visible(self, root: Path, name: bytes) -> bool:
        try:
            self.workspace.path(str(root / os.fsdecode(name)))
            return True
        except (OSError, ToolInputError):
            return False

    async def status(self, args: GitPath) -> JsonValue:
        git, root, selected = await self._repo(args.path)
        raw, truncated = await _run_git(git, root, ["status", "--porcelain=v1", "-z", "--no-renames",
                                                     "--untracked-files=all", "--ignore-submodules=all", "--", selected])
        staged, unstaged, untracked = [], [], []
        for item in raw.split(b"\0")[:-1] if b"\0" in raw else ():
            code, name = item[:2], item[3:]
            if len(item) < 4 or item[2:3] != b" " or not self._visible(root, name):
                continue
            path = self.workspace.display_path(root / os.fsdecode(name))
            if code == b"??":
                untracked.append(path)
            else:
                if code[0:1] != b" ":
                    staged.append({"path": path, "status": code[0:1].decode("ascii", errors="replace")})
                if code[1:2] != b" ":
                    unstaged.append({"path": path, "status": code[1:2].decode("ascii", errors="replace")})
        return {"staged": staged, "unstaged": unstaged, "untracked": untracked, "truncated": truncated}

    async def diff(self, args: GitDiffArguments) -> JsonValue:
        git, root, selected = await self._repo(args.path)
        flags = ["diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=all"]
        if args.scope == "staged":
            flags.append("--cached")
        names, truncated = await _run_git(git, root, [*flags, "--name-only", "-z", "--", selected])
        if truncated:
            raise ToolInputError("git_output_limit")
        paths = [os.fsdecode(name) for name in names.split(b"\0") if name and self._visible(root, name)]
        diff = bytearray()
        batch = []
        size = 0
        for name in [*paths, None]:
            if batch and (name is None or size + len(name) > 6000):
                output, truncated = await _run_git(git, root, [*flags, "--", *batch])
                diff.extend(output[:max(0, _GIT_LIMIT - len(diff))])
                if truncated or len(diff) >= _GIT_LIMIT:
                    truncated = True
                    break
                batch, size = [], 0
            if name is not None:
                batch.append(name)
                size += len(name) + 4
        return {"scope": args.scope, "diff": diff.decode("utf-8", errors="replace"), "truncated": truncated}


async def _run_git(git: Path, cwd: Path, args: list[str], *, not_repo: bool = False) -> tuple[bytes, bool]:
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "HOME", "USERPROFILE", "PATH") if key in os.environ}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        result = await capture_process(
            [str(git), "--no-pager", "--literal-pathspecs", "-c", "core.fsmonitor=false", *args],
            cwd, env, timeout=15, limit=_GIT_LIMIT,
        )
    except OSError:
        raise ToolInputError("git_unavailable") from None
    if result.timed_out:
        raise ToolInputError("git_timeout")
    if result.code != 0:
        raise ToolInputError("git_not_repository" if not_repo else "git_failed")
    output, truncated = result.stdout.render()
    if truncated and (args[0] == "status" or "--name-only" in args):
        # The middle of a truncated byte stream cannot be treated as complete porcelain records.
        raise ToolInputError("git_output_limit")
    return output, truncated

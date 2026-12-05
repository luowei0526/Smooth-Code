import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path, PureWindowsPath

from smooth_code.tools.base import ToolInputError
from smooth_code.utils.exceptions import AgentError

_INTERNAL_NAMES = frozenset({"auth.json", ".git", ".venv", ".pytest_cache", "__pycache__"})


class Workspace:
    def __init__(self, root: Path) -> None:
        try:
            self.root = root.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise AgentError("工作区目录不可访问。") from None
        if not self.root.is_dir():
            raise AgentError("工作区必须是目录。")

    def path(self, value: str) -> Path:
        windows_path = PureWindowsPath(value)
        if windows_path.anchor or "\x00" in value:
            raise ToolInputError("invalid_path")
        for part in windows_path.parts:
            if part == ".." or ":" in part or part.rstrip(" .") != part or PureWindowsPath(part).is_reserved():
                raise ToolInputError("invalid_path")
        self._check_names(windows_path.parts)

        try:
            resolved = self.root.joinpath(*windows_path.parts).resolve()
        except (OSError, RuntimeError, ValueError):
            raise ToolInputError("invalid_path") from None
        if not resolved.is_relative_to(self.root):
            raise ToolInputError("path_outside_workspace")
        self._check_names(resolved.relative_to(self.root).parts)
        return resolved

    def directory(self, value: str) -> Path:
        directory = self.path(value)
        if not directory.is_dir():
            raise ToolInputError("not_directory" if directory.exists() else "not_found")
        return directory

    def file(self, value: str) -> Path:
        path = self.path(value)
        if not path.is_file():
            raise ToolInputError("not_file" if path.exists() else "not_found")
        return path

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _check_names(self, parts: tuple[str, ...]) -> None:
        if any(part.casefold() in _INTERNAL_NAMES for part in parts):
            raise ToolInputError("excluded_path")

    async def entries(self, directory: Path) -> list[tuple[Path, str]]:
        entries = []
        with os.scandir(directory) as scan:
            for index, entry in enumerate(scan):
                if index % 128 == 0:
                    await asyncio.sleep(0)
                path = Path(entry.path)
                try:
                    self.path(self.relative(path))
                    if entry.is_symlink() or path.is_junction():
                        kind = "link"
                    elif entry.is_dir(follow_symlinks=False):
                        kind = "directory"
                    elif entry.is_file(follow_symlinks=False):
                        kind = "file"
                    else:
                        continue
                except (ToolInputError, OSError):
                    continue
                entries.append((path, kind))
        return entries

    async def files(self, root: Path) -> AsyncIterator[Path]:
        if root.is_file():
            yield root
            return
        if not root.is_dir():
            raise ToolInputError("not_directory" if root.exists() else "not_found")

        async def ordered_entries(directory: Path) -> Iterator[tuple[Path, str]]:
            entries = await self.entries(directory)
            return iter(sorted(entries, key=lambda item: item[0].name + ("/" if item[1] == "directory" else "")))

        stack = [await ordered_entries(root)]
        while stack:
            entry = next(stack[-1], None)
            if entry is None:
                stack.pop()
                continue
            path, kind = entry
            if kind == "file":
                yield path
            elif kind == "directory":
                try:
                    stack.append(await ordered_entries(path))
                except (FileNotFoundError, PermissionError):
                    continue

import asyncio
import os
import stat
from collections.abc import AsyncIterator, Iterator
from pathlib import Path, PureWindowsPath

from smooth_code.config import AUTH_TEMP_PREFIX
from smooth_code.security.rules import user_config_directory
from smooth_code.tools.base import ToolInputError
from smooth_code.utils.exceptions import AgentError

_INTERNAL_NAMES = frozenset({"auth.json", ".git", ".venv", ".pytest_cache", "__pycache__", ".smooth-code-worktrees"})


class Workspace:
    def __init__(self, root: Path, *, protected: tuple[Path, ...] = (), session_output: bool = False) -> None:
        try:
            self.root = root.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise AgentError("工作区目录不可访问。") from None
        if not self.root.is_dir():
            raise AgentError("工作区必须是目录。")
        self._protected = tuple(location for path in protected for location in (path.absolute(), path.resolve()))
        memory_home = user_config_directory() / "data"
        self._protected += (memory_home.absolute(),)
        try:
            self._protected += (memory_home.resolve(),)
        except (OSError, RuntimeError):
            pass
        self._session_output = session_output

    def path(self, value: str) -> Path:
        windows_path = PureWindowsPath(value)
        native = Path(value)
        if "\x00" in value or value.startswith(("//", "\\\\")):
            raise ToolInputError("invalid_path")
        if windows_path.anchor and not native.is_absolute():
            raise ToolInputError("invalid_path")
        parts = native.parts[1:] if native.is_absolute() else windows_path.parts
        for part in parts:
            if part == ".." or ":" in part or part.rstrip(" .") != part or PureWindowsPath(part).is_reserved():
                raise ToolInputError("invalid_path")
        candidate = native if native.is_absolute() else self.root.joinpath(*parts)
        if not candidate.is_relative_to(self.root):
            raise ToolInputError("path_outside_workspace")
        self._check_exclusions(candidate)

        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            raise ToolInputError("invalid_path") from None
        if not resolved.is_relative_to(self.root):
            raise ToolInputError("path_outside_workspace")
        self._check_exclusions(resolved)
        self._check_links(candidate)
        if resolved != candidate:
            self._check_links(resolved)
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

    def _check_exclusions(self, path: Path) -> None:
        parts = (part.casefold() for part in path.relative_to(self.root).parts)
        if any(part in _INTERNAL_NAMES or part.startswith(AUTH_TEMP_PREFIX) for part in parts):
            raise ToolInputError("excluded_path")
        if any(path.is_relative_to(protected) for protected in self._protected):
            raise ToolInputError("excluded_path")
        parts = tuple(part.casefold() for part in path.parts)
        if any(pair == ("data", "project_memory") for pair in zip(parts, parts[1:])):
            raise ToolInputError("excluded_path")
        if not self._session_output and any(pair == ("data", "sessions") for pair in zip(parts, parts[1:])):
            raise ToolInputError("excluded_path")

    def _check_links(self, path: Path) -> None:
        current = self.root
        for part in path.relative_to(self.root).parts:
            current /= part
            try:
                info = current.lstat()
            except FileNotFoundError:
                return
            is_reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            if is_reparse or stat.S_ISLNK(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1):
                raise ToolInputError("path_link_blocked")

    def snapshot(self, path: Path) -> tuple[tuple[int, ...], ...]:
        """Compare the checked target and its parent chain across an approval wait."""
        current = self.root
        records = []
        for part in (".", *path.relative_to(self.root).parts):
            current /= part
            try:
                info = current.lstat()
            except FileNotFoundError:
                records.append(())
                continue
            identity = (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode))
            if stat.S_ISREG(info.st_mode):
                identity += (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            records.append(identity)
        return tuple(records)

    async def entries(self, directory: Path) -> list[tuple[Path, str]]:
        directory = self.directory(str(directory))
        entries = []
        with os.scandir(directory) as scan:
            for index, entry in enumerate(scan):
                if index % 128 == 0:
                    await asyncio.sleep(0)
                path = Path(entry.path)
                try:
                    self.path(self.relative(path))
                    if entry.is_dir(follow_symlinks=False):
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
        root = self.path(str(root))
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
                try:
                    safe_path = self.file(str(path))
                except (ToolInputError, OSError):
                    continue
                yield safe_path
            elif kind == "directory":
                try:
                    stack.append(await ordered_entries(path))
                except (ToolInputError, FileNotFoundError, PermissionError):
                    continue

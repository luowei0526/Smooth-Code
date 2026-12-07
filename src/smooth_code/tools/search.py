from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator
from fnmatch import fnmatchcase
from pathlib import Path, PureWindowsPath
from typing import Annotated

import regex
from pathspec import GitIgnoreSpec
from pydantic import Field, JsonValue

from smooth_code.security.command_guard import command_search_path
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.processes import capture_process

_LINE_BYTES = 64 * 1024
_RG_BYTES = 16 * 1024 * 1024
_RG_TIMEOUT = 20

Pattern = Annotated[str, Field(min_length=1, max_length=512)]


class SearchArguments(Arguments):
    path: RelativePath = "."
    include: Annotated[list[Pattern], Field(max_length=20)] = Field(default_factory=list)
    exclude: Annotated[list[Pattern], Field(max_length=20)] = Field(default_factory=list)
    include_hidden: bool = False
    include_ignored: bool = False
    limit: Annotated[int, Field(ge=1, le=100)] = 100
    cursor: Annotated[str, Field(max_length=5000)] | None = None


class FileSearchArguments(SearchArguments):
    pattern: Pattern


class TextSearchArguments(SearchArguments):
    query: Pattern
    case_sensitive: bool = True
    regex: bool = False
    context: Annotated[int, Field(ge=0, le=5)] = 0


def bundled_rg() -> Path:
    return Path(__file__).resolve().parents[1] / "_vendor" / ("rg.exe" if os.name == "nt" else "rg")


def find_rg() -> Path | None:
    bundled = bundled_rg()
    for candidate in (bundled, *(path / bundled.name for path in command_search_path())):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.absolute()
    return None


class IgnoreRules:
    def __init__(self, workspace: Workspace, root: Path | None = None) -> None:
        self.workspace = workspace
        self.root = workspace.root if root is None else root
        self._specs: dict[Path, GitIgnoreSpec] = {}

    def _spec(self, folder: Path) -> GitIgnoreSpec:
        if folder not in self._specs:
            try:
                with self.workspace.file(str(folder / ".gitignore")).open(encoding="utf-8-sig") as source:
                    text = source.read(1024 * 1024 + 1)
                if len(text) > 1024 * 1024:
                    text = ""
            except (OSError, ToolInputError, UnicodeError):
                text = ""
            self._specs[folder] = GitIgnoreSpec.from_lines(text.splitlines())
        return self._specs[folder]

    def ignored(self, path: Path) -> bool:
        root = self.root
        folders = [root]
        parts = path.relative_to(root).parts
        for count in range(1, len(parts) + 1):
            candidate = root.joinpath(*parts[:count])
            is_directory = count < len(parts)
            ignored = False
            for folder in folders:
                name = candidate.relative_to(folder).as_posix() + ("/" if is_directory else "")
                match = self._spec(folder).check_file(name).include
                if match is not None:
                    ignored = match
            if ignored:
                return True
            if is_directory:
                folders.append(candidate)
        return False


class SearchTools:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def tools(self) -> tuple[Tool, Tool]:
        read = ToolAccess(Operation.READ, "path", parallel_safe=True, allow_external_path=True)
        return (
            make_tool("SearchFiles", "Find local files by glob with filters and a pagination cursor.",
                      FileSearchArguments, self.search_files, access=read),
            make_tool("SearchText", "Find literal text or regex matches with line numbers, context and pagination.",
                      TextSearchArguments, self.search_text, access=read),
        )

    async def search_files(self, args: FileSearchArguments) -> JsonValue:
        try:
            async with asyncio.timeout(_RG_TIMEOUT):
                return await self._search_files(args)
        except TimeoutError:
            raise ToolInputError("search_limit") from None

    async def _search_files(self, args: FileSearchArguments) -> JsonValue:
        root = self.workspace.directory(args.path)
        pattern = _glob_parts(args.pattern)
        key, previous = _cursor(args)
        matches = []
        for path in await self._candidates(root, args, find_rg()):
            name = self.workspace.display_path(path)
            if (name, 0) > previous and _matches_glob(path.relative_to(root).parts, pattern):
                matches.append(name)
                if len(matches) > args.limit:
                    break
        next_key = (matches[min(len(matches), args.limit) - 1], 0) if matches else ("", 0)
        return _page("files", matches, args.limit, key, next_key)

    async def search_text(self, args: TextSearchArguments) -> JsonValue:
        try:
            async with asyncio.timeout(_RG_TIMEOUT):
                return await self._search_text(args)
        except TimeoutError:
            raise ToolInputError("search_limit") from None

    async def _search_text(self, args: TextSearchArguments) -> JsonValue:
        root = self.workspace.path(args.path)
        key, previous = _cursor(args)
        rg = None if root.is_file() else find_rg()
        pattern = _compile(args) if rg is None else None
        paths = [path for path in await self._candidates(root, args, rg)
                 if self.workspace.display_path(path) >= previous[0]]
        cwd = self.workspace.root if root.is_relative_to(self.workspace.root) else root
        matches = []
        async for row in self._matches(paths, args, rg, pattern, root.is_file(), previous, cwd):
            if (row["path"], row["line"]) > previous:
                matches.append(row)
                if len(matches) > args.limit:
                    break
        page = matches[:args.limit]
        if args.context:
            await self._context(page, args.context)
        next_key = (page[-1]["path"], page[-1]["line"]) if page else ("", 0)
        return _page("matches", matches, args.limit, key, next_key)

    async def _candidates(self, root: Path, args: SearchArguments, rg: Path | None) -> list[Path]:
        include = tuple(map(_glob_parts, args.include))
        exclude = tuple(map(_glob_parts, args.exclude))
        if root.is_file():
            parts = (root.name,)
            return [self.workspace.file(str(root))] if _passes_globs(parts, include, exclude) else []
        self.workspace.directory(str(root))
        external = not root.is_relative_to(self.workspace.root)
        ignore = IgnoreRules(self.workspace, root if external else None)
        if rg is None or external:
            names = [path async for path in self.workspace.files(root)]
        else:
            flags = ["--files", "--null", "--hidden"]
            if args.include_ignored:
                flags.append("--no-ignore")
            else:
                flags.extend(("--no-ignore-dot", "--no-ignore-exclude", "--no-ignore-global", "--no-ignore-parent",
                              "--no-require-git"))
            for exclusion in (".git", ".venv", "data/sessions", "data/project_memory"):
                flags.extend(("--glob", f"!**/{exclusion}/**"))
            code, output = await _rg(rg, root, flags)
            names = [root / os.fsdecode(name) for name in output.split(b"\0") if code == 0 and name]
        candidates = []
        for index, path in enumerate(names):
            if index % 128 == 0:
                await asyncio.sleep(0)
            parts = path.relative_to(root).parts
            if ((not args.include_hidden and any(part.startswith(".") for part in parts))
                    or not _passes_globs(parts, include, exclude)):
                continue
            try:
                checked = self.workspace.file(str(path))
                if args.include_ignored or not ignore.ignored(checked):
                    candidates.append(checked)
            except (ToolInputError, OSError):
                continue
        return sorted(candidates, key=self.workspace.display_path)

    async def _matches(self, paths, args, rg, pattern, explicit, previous, cwd: Path) -> AsyncIterator[dict]:
        if rg is None:
            for path in paths:
                try:
                    name = self.workspace.display_path(path)
                    after = previous[1] if name == previous[0] else 0
                    for row in await _python_matches(path, pattern, after, args.limit + 1):
                        yield {"path": name, **row}
                except (UnicodeError, OSError) as error:
                    if explicit:
                        if isinstance(error, UnicodeError):
                            raise ToolInputError("invalid_text_encoding") from None
                        raise
            return
        flags = ["--json", "--sort", "path", "--case-sensitive" if args.case_sensitive else "--ignore-case"]
        if not args.regex:
            flags.append("--fixed-strings")
        flags.extend(("-e", args.query))
        names = [path.relative_to(cwd).as_posix() for path in paths]
        groups = []
        if paths and self.workspace.display_path(paths[0]) == previous[0]:
            groups.append(([names.pop(0)], previous[1] + args.limit + 1))
        groups.extend((batch, args.limit + 1) for batch in _batches(names))
        for batch, limit in groups or [(None, 1)]:
            if batch is None and not args.regex:
                return
            targets = [f"./{name}" for name in batch] if batch is not None else ["-"]
            _code, output = await _rg(rg, cwd, [*flags, "--max-count", str(limit), "--", *targets],
                                      regex_mode=args.regex)
            rows = []
            for line in output.splitlines():
                record = json.loads(line)
                data = record["data"]
                if record["type"] == "match" and batch is not None:
                    name = data["path"].get("text")
                    text = data["lines"].get("text")
                    if name is not None and text is not None:
                        start = data["submatches"][0]["start"] if data["submatches"] else 0
                        col = len(text.encode("utf-8")[:start].decode("utf-8", errors="ignore"))
                        rows.append({"path": self.workspace.display_path(cwd / name),
                                     **_row(data["line_number"], text.rstrip("\r\n"), col)})
                if record["type"] == "end":
                    if data["binary_offset"] is None:
                        for row in rows:
                            yield row
                    rows.clear()

    async def _context(self, rows: list[dict], count: int) -> None:
        by_path: dict[str, list[dict]] = {}
        for row in rows:
            row["context"] = []
            by_path.setdefault(row["path"], []).append(row)
        for path, matches in by_path.items():
            wanted: dict[int, list[dict]] = {}
            for row in matches:
                for number in range(max(1, row["line"] - count), row["line"] + count + 1):
                    if number != row["line"]:
                        wanted.setdefault(number, []).append(row)
            if not wanted:
                continue
            end = max(wanted)
            try:
                async for number, text in _lines(self.workspace.file(path)):
                    if number > end:
                        break
                    for row in wanted.get(number, ()):
                        row["context"].append({"line": number, "text": text[:512]})
            except (OSError, UnicodeError, ToolInputError):
                continue


async def _rg(program: Path, root: Path, args: list[str], *, regex_mode: bool = False) -> tuple[int, bytes]:
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
    try:
        result = await capture_process([str(program), "--no-config", *args], root, env,
                                       timeout=_RG_TIMEOUT, limit=_RG_BYTES)
    except OSError:
        raise ToolInputError("search_unavailable") from None
    output, truncated = result.stdout.render()
    if result.timed_out or truncated:
        raise ToolInputError("search_limit")
    if result.code not in (0, 1):
        stderr, _ = result.stderr.render(4096)
        if regex_mode and (b"regex parse error" in stderr or b"error parsing regex" in stderr):
            raise ToolInputError("invalid_regex")
        raise ToolInputError("search_failed")
    return result.code, output


def _batches(names: list[str]):
    batch, size = [], 0
    for name in names:
        size += len(name) + 4
        if batch and (size > 16000 or len(batch) >= 96):
            yield batch
            batch, size = [], len(name) + 4
        batch.append(name)
    if batch:
        yield batch


def _compile(args: TextSearchArguments):
    flags = 0 if args.case_sensitive else regex.IGNORECASE
    try:
        return regex.compile(args.query if args.regex else regex.escape(args.query), flags)
    except regex.error:
        raise ToolInputError("invalid_regex") from None


async def _lines(path: Path):
    with path.open("rb") as source:
        number = 0
        while data := source.readline(_LINE_BYTES + 1):
            number += 1
            if number % 128 == 0:
                await asyncio.sleep(0)
            if len(data) > _LINE_BYTES:
                while data and not data.endswith(b"\n"):
                    await asyncio.sleep(0)
                    data = source.readline(_LINE_BYTES + 1)
                continue
            if b"\0" in data:
                raise UnicodeError
            yield number, data.decode("utf-8-sig" if number == 1 else "utf-8").rstrip("\r\n")


async def _python_matches(path: Path, pattern, after: int, limit: int) -> list[dict]:
    rows = []
    async for number, text in _lines(path):
        if number <= after or len(rows) >= limit:
            continue
        try:
            match = pattern.search(text, timeout=0.02)
        except TimeoutError:
            raise ToolInputError("search_limit") from None
        if match is not None:
            rows.append(_row(number, text, match.start()))
    return rows


def _row(number: int, text: str, col: int) -> dict:
    start = max(0, col - 100)
    return {"line": number, "text": text[start:start + 512], "text_truncated": start > 0 or len(text) > 512}


def _cursor(args: SearchArguments) -> tuple[str, tuple[str, int]]:
    key = hashlib.sha256(args.model_dump_json(exclude={"cursor", "limit"}).encode()).hexdigest()[:16]
    if args.cursor is None:
        return key, ("", 0)
    try:
        old_key, path, line = json.loads(args.cursor)
        if old_key != key or not isinstance(path, str) or type(line) is not int or line < 0:
            raise ValueError
    except (ValueError, TypeError):
        raise ToolInputError("invalid_cursor") from None
    return key, (path, line)


def _page(name, results, limit, key, next_key):
    truncated = len(results) > limit
    result = {name: results[:limit], "truncated": truncated}
    if truncated:
        result["next_cursor"] = json.dumps([key, *next_key], ensure_ascii=False)
    return result


def _glob_parts(value: str) -> tuple[str, ...]:
    pattern = PureWindowsPath(value)
    if pattern.anchor or not pattern.parts or any(part == ".." or ":" in part or "\0" in part for part in pattern.parts):
        raise ToolInputError("invalid_pattern")
    return pattern.parts


def _passes_globs(parts, include, exclude) -> bool:
    return (not include or any(_matches_glob(parts, glob) for glob in include)) and not any(
        _matches_glob(parts, glob) for glob in exclude)


def _matches_glob(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    offsets = {0}
    for token in pattern:
        if not offsets:
            return False
        if token == "**":
            offsets = set(range(min(offsets), len(parts) + 1))
        else:
            offsets = {index + 1 for index in offsets if index < len(parts) and fnmatchcase(parts[index], token)}
    return len(parts) in offsets

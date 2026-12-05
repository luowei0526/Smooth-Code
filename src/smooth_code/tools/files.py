import asyncio
import os
import stat
import tempfile
from collections.abc import AsyncIterator, Iterator
from fnmatch import fnmatchcase
from pathlib import Path, PureWindowsPath
from typing import Annotated, BinaryIO

from pydantic import Field, JsonValue

from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.output_reader import OutputPage, read_output
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace

PAGE_BYTES = 64 * 1024
WRITE_BYTES = 1024 * 1024
EDIT_BYTES = 4 * 1024 * 1024
MAX_RESULTS = 100


class TextPage(Arguments):
    path: RelativePath
    start_line: Annotated[int, Field(ge=1)] = 1
    max_lines: Annotated[int, Field(ge=1, le=1000)] = 200


class WriteFileArguments(Arguments):
    path: RelativePath
    content: Annotated[str, Field(max_length=WRITE_BYTES)]
    overwrite: bool = False


class EditFileArguments(Arguments):
    path: RelativePath
    old_text: Annotated[str, Field(min_length=1, max_length=WRITE_BYTES)]
    new_text: Annotated[str, Field(max_length=WRITE_BYTES)]


class DirectoryArguments(Arguments):
    path: RelativePath = "."


class FileSearchArguments(DirectoryArguments):
    pattern: Annotated[str, Field(min_length=1, max_length=512)]


class TextSearchArguments(DirectoryArguments):
    query: Annotated[str, Field(min_length=1, max_length=512)]
    case_sensitive: bool = True


class FileTools:
    def __init__(self, workspace: Workspace, output_workspace: Workspace | None = None) -> None:
        self.workspace = workspace
        self.output_workspace = output_workspace

    def tools(self) -> Iterator[Tool]:
        yield make_tool("ReadFile", "Read a page of a UTF-8 workspace file. Line numbers start at 1.",
                        TextPage, self.read_file, access=ToolAccess(Operation.READ, "path", parallel_safe=True))
        yield make_tool("WriteFile", "Write UTF-8 text at a workspace path. Set overwrite to replace an existing file.",
                        WriteFileArguments, self.write_file,
                        access=ToolAccess(Operation.CREATE, "path", overwrite_argument="overwrite"))
        yield make_tool("EditFile", "Replace one exact occurrence of old_text in a workspace UTF-8 file.",
                        EditFileArguments, self.edit_file, access=ToolAccess(Operation.WRITE, "path"))
        yield make_tool("ListDirectory", "List immediate workspace entries, including their types.",
                        DirectoryArguments, self.list_directory, access=ToolAccess(Operation.READ, "path", parallel_safe=True))
        yield make_tool("SearchFiles", "Find files using a glob relative to path. ** matches any directory depth.",
                        FileSearchArguments, self.search_files, access=ToolAccess(Operation.READ, "path", parallel_safe=True))
        yield make_tool("SearchText", "Find literal text in workspace files and return matching line numbers.",
                        TextSearchArguments, self.search_text, access=ToolAccess(Operation.READ, "path", parallel_safe=True))
        yield make_tool("ReadToolOutput", "Read archived output by relative path and lines, character offset, or literal query.",
                        OutputPage, self.read_output, access=ToolAccess(Operation.READ, "path", output_scope=True, parallel_safe=True))

    async def read_file(self, args: TextPage) -> JsonValue:
        return await _read_page(self.workspace, args)

    async def read_output(self, args: OutputPage) -> JsonValue:
        if self.output_workspace is None:
            raise ToolInputError("output_unavailable")
        path = self.output_workspace.file(args.path)
        return await read_output(path, self.output_workspace.relative(path), args)

    async def write_file(self, args: WriteFileArguments) -> JsonValue:
        path = self.workspace.path(args.path)
        if path.exists() and not path.is_file():
            raise ToolInputError("not_file")
        data = _encode_text(args.content, WRITE_BYTES)
        _write_atomically(path, data, overwrite=args.overwrite)
        return {"path": self.workspace.relative(path), "bytes_written": len(data)}

    async def edit_file(self, args: EditFileArguments) -> JsonValue:
        path = self.workspace.file(args.path)
        with path.open("rb") as source:
            data = source.read(EDIT_BYTES + 1)
        if len(data) > EDIT_BYTES:
            raise ToolInputError("file_too_large")
        text = _decode_text(data)
        old_text = _match_newlines(args.old_text, text)
        new_text = _match_newlines(args.new_text, text)
        start = text.find(old_text)
        if start == -1:
            raise ToolInputError("text_not_found")
        if text.find(old_text, start + 1) != -1:
            raise ToolInputError("ambiguous_match")
        edited = _encode_text(text[:start] + new_text + text[start + len(old_text):], EDIT_BYTES)
        _write_atomically(path, edited, overwrite=True)
        return {"path": self.workspace.relative(path), "replacements": 1}

    async def list_directory(self, args: DirectoryArguments) -> JsonValue:
        directory = self.workspace.directory(args.path)
        entries = sorted(await self.workspace.entries(directory), key=lambda entry: entry[0].name)
        return {
            "path": self.workspace.relative(directory),
            "entries": [{"name": path.name, "type": kind} for path, kind in entries[:MAX_RESULTS]],
            "truncated": len(entries) > MAX_RESULTS,
        }

    async def search_files(self, args: FileSearchArguments) -> JsonValue:
        root = self.workspace.directory(args.path)
        pattern = _glob_parts(args.pattern)
        matches = []
        async for path in self.workspace.files(root):
            if _matches_glob(path.relative_to(root).parts, pattern):
                if len(matches) == MAX_RESULTS:
                    return {"files": matches, "truncated": True}
                matches.append(self.workspace.relative(path))
        return {"files": matches, "truncated": False}

    async def search_text(self, args: TextSearchArguments) -> JsonValue:
        root = self.workspace.path(args.path)
        query = args.query if args.case_sensitive else args.query.casefold()
        matches: list[JsonValue] = []
        async for path in self.workspace.files(root):
            try:
                async for match in _search_lines(path, query, args.case_sensitive):
                    if len(matches) == MAX_RESULTS:
                        return {"matches": matches, "truncated": True}
                    matches.append({"path": self.workspace.relative(path), **match})
            except (ToolInputError, OSError):
                if root == path:
                    raise
        return {"matches": matches, "truncated": False}


async def _read_page(workspace: Workspace, args: TextPage) -> JsonValue:
    path = workspace.file(args.path)
    lines = []
    page_bytes = 0
    next_line = None
    with path.open("rb") as source:
        async for number, raw in _raw_lines(source):
            if number < args.start_line:
                continue
            if len(lines) == args.max_lines or (lines and (raw is None or page_bytes + len(raw) > PAGE_BYTES)):
                next_line = number
                break
            if raw is None:
                raise ToolInputError("line_too_long", result={"line": number, "next_line": number + 1})
            lines.append(_decode_text(raw, first_line=number == 1))
            page_bytes += len(raw)
    return {
        "path": workspace.relative(path), "start_line": args.start_line,
        "end_line": args.start_line + len(lines) - 1, "next_line": next_line, "content": "".join(lines),
    }


async def _raw_lines(source: BinaryIO) -> AsyncIterator[tuple[int, bytes | None]]:
    number = 0
    while raw := source.readline(PAGE_BYTES + 1):
        number += 1
        if number % 128 == 0:
            await asyncio.sleep(0)
        if len(raw) <= PAGE_BYTES:
            yield number, raw
            continue
        yield number, None
        while raw and not raw.endswith(b"\n"):
            await asyncio.sleep(0)
            raw = source.readline(PAGE_BYTES + 1)


async def _search_lines(path: Path, query: str, case_sensitive: bool) -> AsyncIterator[dict[str, JsonValue]]:
    # Buffer the file's matches so a decoding error discards them together.
    matches = []
    with path.open("rb") as source:
        if b"\0" in source.peek(1):
            raise ToolInputError("invalid_text_encoding")
        async for number, raw in _raw_lines(source):
            if raw is None:
                continue
            text = _decode_text(raw, first_line=number == 1).rstrip("\r\n")
            haystack = text if case_sensitive else text.casefold()
            index = haystack.find(query)
            if index >= 0:
                start = max(0, index - 100)
                matches.append({
                    "line": number, "text": text[start:start + 512],
                    "text_truncated": start > 0 or len(text) > 512,
                })
                if len(matches) > MAX_RESULTS:
                    break
    for match in matches:
        yield match


def _decode_text(data: bytes, *, first_line: bool = False) -> str:
    if b"\0" in data:
        raise ToolInputError("invalid_text_encoding")
    try:
        return data.decode("utf-8-sig" if first_line else "utf-8")
    except UnicodeDecodeError:
        raise ToolInputError("invalid_text_encoding") from None


def _encode_text(text: str, limit: int) -> bytes:
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        raise ToolInputError("invalid_text_encoding") from None
    if b"\0" in data:
        raise ToolInputError("invalid_text_encoding")
    if len(data) > limit:
        raise ToolInputError("file_too_large")
    return data


def _match_newlines(value: str, file_text: str) -> str:
    if "\r\n" in file_text and "\n" not in file_text.replace("\r\n", ""):
        return value.replace("\r\n", "\n").replace("\n", "\r\n")
    return value


def _write_atomically(path: Path, data: bytes, *, overwrite: bool) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".smooth-code-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
        if overwrite:
            if os.name != "nt" and path.exists():
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
            os.replace(temporary, path)
        else:
            # The link atomically claims the final name only if it is still unused.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _glob_parts(value: str) -> tuple[str, ...]:
    pattern = PureWindowsPath(value)
    if pattern.anchor or not pattern.parts or any(part == ".." or ":" in part for part in pattern.parts):
        raise ToolInputError("invalid_pattern")
    return pattern.parts


def _matches_glob(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    # Keep the reachable path offsets after each segment, including ** matching zero segments.
    offsets = {0}
    for token in pattern:
        if not offsets:
            return False
        if token == "**":
            offsets = set(range(min(offsets), len(parts) + 1))
        else:
            offsets = {index + 1 for index in offsets if index < len(parts) and fnmatchcase(parts[index], token)}
    return len(parts) in offsets

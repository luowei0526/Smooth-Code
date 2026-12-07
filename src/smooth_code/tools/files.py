import asyncio
import os
import stat
import tempfile
from collections.abc import AsyncIterator, Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Annotated, BinaryIO

from pydantic import Field, JsonValue, model_validator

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


class Edit(Arguments):
    old_text: Annotated[str, Field(min_length=1, max_length=WRITE_BYTES)]
    new_text: Annotated[str, Field(max_length=WRITE_BYTES)]


class EditFileArguments(Arguments):
    path: RelativePath
    old_text: Annotated[str, Field(min_length=1, max_length=WRITE_BYTES)] | None = None
    new_text: Annotated[str, Field(max_length=WRITE_BYTES)] | None = None
    edits: Annotated[list[Edit], Field(min_length=1, max_length=20)] | None = None

    @model_validator(mode="after")
    def _one_form(self):
        if self.edits is None:
            if self.old_text is None or self.new_text is None:
                raise ValueError("Provide old_text and new_text or edits.")
        elif self.old_text is not None or self.new_text is not None:
            raise ValueError("Choose one edit format.")
        return self


class DeleteFileArguments(Arguments):
    path: RelativePath


class DirectoryArguments(Arguments):
    path: RelativePath = "."


class FileTools:
    def __init__(self, workspace: Workspace, output_workspace: Workspace | None = None) -> None:
        self.workspace = workspace
        self.output_workspace = output_workspace

    def tools(self) -> Iterator[Tool]:
        yield make_tool("ReadFile", "Read a page of a UTF-8 file. Line numbers start at 1. "
                        "External absolute paths are subject to permissions.",
                        TextPage, self.read_file,
                        access=ToolAccess(Operation.READ, "path", parallel_safe=True, allow_external_path=True))
        yield make_tool("WriteFile", "Write UTF-8 text to a local path. Set overwrite to replace an existing file. "
                        "External absolute paths are subject to permissions.",
                        WriteFileArguments, self.write_file,
                        access=ToolAccess(Operation.CREATE, "path", overwrite_argument="overwrite", allow_external_path=True))
        yield make_tool("EditFile", "Replace unique exact text in one UTF-8 file. Use edits for an atomic batch.",
                        EditFileArguments, self.edit_file, access=ToolAccess(Operation.WRITE, "path", allow_external_path=True))
        yield make_tool("DeleteFile", "Permanently delete one regular file. External absolute paths are subject to permissions.",
                        DeleteFileArguments, self.delete_file,
                        access=ToolAccess(Operation.DELETE, "path", allow_external_path=True))
        yield make_tool("ListDirectory", "List immediate directory entries, including their types.",
                        DirectoryArguments, self.list_directory,
                        access=ToolAccess(Operation.READ, "path", parallel_safe=True, allow_external_path=True))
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
        return {"path": self.workspace.display_path(path), "bytes_written": len(data)}

    async def delete_file(self, args: DeleteFileArguments) -> JsonValue:
        path = self.workspace.file(args.path)
        path.unlink()
        return {"path": self.workspace.display_path(path)}

    async def edit_file(self, args: EditFileArguments) -> JsonValue:
        path = self.workspace.file(args.path)
        snapshot = self.workspace.snapshot(path)
        with path.open("rb") as source:
            data = source.read(EDIT_BYTES + 1)
        if len(data) > EDIT_BYTES:
            raise ToolInputError("file_too_large")
        text = _decode_text(data)
        edits = args.edits
        if edits is None:
            assert args.old_text is not None and args.new_text is not None
            edits = [Edit(old_text=args.old_text, new_text=args.new_text)]
        locations = []
        for index, edit in enumerate(edits, 1):
            old_text = _match_newlines(edit.old_text, text)
            start = text.find(old_text)
            if start == -1:
                anchor = old_text.partition("\n")[0].strip()
                hints = (number for number, line in enumerate(text.splitlines(), 1) if anchor and anchor in line)
                raise ToolInputError("text_not_found", result={"edit": index, "candidate_lines": list(islice(hints, 5))})
            next_start = text.find(old_text, start + 1)
            if next_start != -1:
                lines = []
                while start != -1 and len(lines) < 5:
                    lines.append(text.count("\n", 0, start) + 1)
                    start = text.find(old_text, start + 1)
                raise ToolInputError("ambiguous_match", result={"edit": index, "candidate_lines": lines})
            locations.append((start, start + len(old_text), index, _match_newlines(edit.new_text, text)))
        position = 0
        chunks = []
        for start, end, index, replacement in sorted(locations):
            if start < position:
                raise ToolInputError("overlapping_edits", result={"edit": index, "candidate_lines": [text.count("\n", 0, start) + 1]})
            chunks.extend((text[position:start], replacement))
            position = end
        edited = _encode_text("".join(chunks) + text[position:], EDIT_BYTES)
        def confirm_original() -> None:
            if self.workspace.file(args.path) != path or self.workspace.snapshot(path) != snapshot:
                raise ToolInputError("edit_target_changed")
            with path.open("rb") as source:
                if source.read(EDIT_BYTES + 1) != data:
                    raise ToolInputError("edit_target_changed")

        _write_atomically(path, edited, overwrite=True, before_replace=confirm_original)
        return {"path": self.workspace.display_path(path), "replacements": len(edits)}

    async def list_directory(self, args: DirectoryArguments) -> JsonValue:
        directory = self.workspace.directory(args.path)
        entries = sorted(await self.workspace.entries(directory), key=lambda entry: entry[0].name)
        return {
            "path": self.workspace.display_path(directory),
            "entries": [{"name": path.name, "type": kind} for path, kind in entries[:MAX_RESULTS]],
            "truncated": len(entries) > MAX_RESULTS,
        }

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
        "path": workspace.display_path(path), "start_line": args.start_line,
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


def _write_atomically(
    path: Path, data: bytes, *, overwrite: bool, before_replace: Callable[[], None] | None = None,
) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".smooth-code-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
        if overwrite:
            if os.name != "nt" and path.exists():
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
            if before_replace is not None:
                before_replace()
            os.replace(temporary, path)
        else:
            # The link atomically claims the final name only if it is still unused.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

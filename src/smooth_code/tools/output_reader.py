import asyncio
import re
from pathlib import Path
from typing import Annotated, TextIO

from pydantic import Field, JsonValue

from smooth_code.tools.base import ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath

PAGE_CHARS = 4_000
_CHUNK = 8_192


class OutputPage(Arguments):
    path: RelativePath
    start: Annotated[int, Field(ge=0, description="Zero-based character offset for reading or searching.")] | None = None
    length: Annotated[int, Field(ge=1, le=PAGE_CHARS)] | None = None
    start_line: Annotated[int, Field(ge=1, description="One-based first line to read.")] = 1
    end_line: Annotated[int, Field(ge=1, description="One-based inclusive last line to read.")] | None = None
    max_lines: Annotated[int, Field(ge=1, le=1000)] = 200
    query: Annotated[str, Field(min_length=1, max_length=256)] | None = None
    case_sensitive: bool = True
    max_matches: Annotated[int, Field(ge=1, le=20)] = 20


async def read_output(path: Path, relative: str, args: OutputPage) -> JsonValue:
    try:
        with path.open(encoding="utf-8", newline="\n") as source:
            if args.query is not None:
                if args.end_line is not None or args.start_line != 1 or args.length is not None:
                    raise ToolInputError("invalid_arguments")
                result = await _find(source, args)
            elif args.start is not None or args.length is not None:
                if args.end_line is not None or args.start_line != 1:
                    raise ToolInputError("invalid_arguments")
                result = await _read_chars(source, args.start or 0, args.length or PAGE_CHARS)
            else:
                if args.end_line is not None and args.end_line < args.start_line:
                    raise ToolInputError("invalid_arguments")
                result = await _read_lines(source, args)
    except UnicodeError:
        raise ToolInputError("invalid_text_encoding") from None
    return {"path": relative, **result}


def _text(value: str) -> str:
    if "\x00" in value:
        raise ToolInputError("invalid_text_encoding")
    return value


async def _advance(source: TextIO, start: int) -> tuple[int, int]:
    offset, line = 0, 1
    while offset < start:
        text = _text(source.read(min(_CHUNK, start - offset)))
        if not text:
            break
        offset += len(text)
        line += text.count("\n")
        await asyncio.sleep(0)
    return offset, line


async def _read_chars(source: TextIO, start: int, length: int) -> dict:
    offset, _ = await _advance(source, start)
    text = _text(source.read(length + 1))
    return {"start": offset, "content": text[:length], "next_offset": offset + length if len(text) > length else None}


async def _read_lines(source: TextIO, args: OutputPage) -> dict:
    line, offset = 1, 0
    while line < args.start_line:
        piece = _text(source.readline(_CHUNK))
        if not piece:
            break
        offset += len(piece)
        line += piece.endswith("\n")
        await asyncio.sleep(0)

    parts = []
    next_offset = next_line = None
    end_line = args.start_line - 1
    remaining = PAGE_CHARS
    last = args.start_line + args.max_lines - 1
    if args.end_line is not None:
        last = min(last, args.end_line)

    while args.start_line <= line <= last:
        piece = _text(source.readline(remaining + 1))
        if not piece:
            break
        end_line = line
        content = piece[:remaining]
        parts.append(content)
        offset += len(content)
        remaining -= len(content)
        if len(piece) > len(content):
            # The line is still in progress. Resume by character offset to avoid duplication.
            next_offset = offset
            break
        line += 1
        if not remaining or line > last:
            if (args.end_line is None or line <= args.end_line) and _text(source.read(1)):
                next_line, next_offset = line, offset
            break

    return {"start_line": args.start_line, "end_line": end_line, "next_line": next_line,
            "next_offset": next_offset, "content": "".join(parts)}


async def _find(source: TextIO, args: OutputPage) -> dict:
    assert args.query is not None
    pattern = re.compile(re.escape(args.query), 0 if args.case_sensitive else re.IGNORECASE)
    offset, line = await _advance(source, args.start or 0)
    matches = []
    buffer = ""
    width = len(args.query)
    while True:
        piece = _text(source.read(_CHUNK))
        buffer += piece
        # On non-final chunks reserve any suffix that could start a match crossing the boundary.
        limit = max(0, len(buffer) - width + 1) if piece else len(buffer)
        consumed = limit
        for match in pattern.finditer(buffer):
            if match.start() >= limit:
                break
            matches.append({"offset": offset + match.start(), "line": line + buffer.count("\n", 0, match.start()),
                            "text": buffer[max(0, match.start() - 50):match.start() + 150]})
            if len(matches) >= args.max_matches:
                return {"matches": matches, "next_offset": offset + match.end()}
            consumed = max(consumed, match.end())
        if not piece:
            return {"matches": matches, "next_offset": None}
        line += buffer.count("\n", 0, consumed)
        offset += consumed
        buffer = buffer[consumed:]
        await asyncio.sleep(0)

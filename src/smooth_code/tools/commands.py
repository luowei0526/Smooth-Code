import asyncio
import os
import shutil
from contextlib import suppress
from pathlib import Path
from subprocess import DEVNULL, PIPE
from typing import Annotated, cast

from pydantic import Field, JsonValue

from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace

OUTPUT_BYTES = 64 * 1024
CommandArgument = Annotated[str, Field(max_length=8192)]


class CommandArguments(Arguments):
    executable: Annotated[str, Field(min_length=1, max_length=4096)]
    args: Annotated[list[CommandArgument], Field(max_length=128)] = Field(default_factory=list)
    cwd: RelativePath = "."
    timeout_seconds: Annotated[float, Field(gt=0, le=600, allow_inf_nan=False)] = 30.0


class _CommandOutput(asyncio.SubprocessProtocol):
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.closed: asyncio.Future[None] = loop.create_future()
        self._transport: asyncio.SubprocessTransport | None = None
        self._buffers = {1: bytearray(), 2: bytearray()}
        self._truncated: set[int] = set()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = cast(asyncio.SubprocessTransport, transport)

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        buffer = self._buffers[fd]
        remaining = OUTPUT_BYTES - len(buffer)
        buffer.extend(data[:remaining])
        if len(data) > remaining:
            self._truncated.add(fd)

    def connection_lost(self, exc: Exception | None) -> None:
        if not self.closed.done():
            if exc is None:
                self.closed.set_result(None)
            else:
                self.closed.set_exception(exc)

    def result(self) -> dict[str, JsonValue]:
        return {
            "exit_code": self._transport.get_returncode() if self._transport is not None else None,
            "stdout": self._buffers[1].decode("utf-8", errors="replace"),
            "stderr": self._buffers[2].decode("utf-8", errors="replace"),
            "stdout_truncated": 1 in self._truncated,
            "stderr_truncated": 2 in self._truncated,
        }


def command_tool(workspace: Workspace) -> Tool:
    async def run(args: CommandArguments) -> JsonValue:
        cwd = workspace.directory(args.cwd)
        executable = _executable(workspace, cwd, args.executable)
        if any("\x00" in arg for arg in args.args):
            raise ToolInputError("invalid_arguments")
        return await _run_process(executable, args.args, cwd, args.timeout_seconds)

    return make_tool(
        "RunCommand", "Run an executable with an argument list in a workspace directory. Returns stdout and stderr.",
        CommandArguments, run,
    )


def _executable(workspace: Workspace, cwd: Path, value: str) -> str:
    if "\x00" in value:
        raise ToolInputError("invalid_executable")
    if Path(value).is_absolute():
        candidate = value
    elif any(separator in value for separator in ("/", "\\", ":")):
        candidate = str(workspace.path(f"{workspace.relative(cwd)}/{value}"))
    else:
        candidate = value
    resolved = shutil.which(candidate)
    if resolved is None:
        raise ToolInputError("executable_not_found")
    executable = Path(resolved).resolve()
    if os.name == "nt" and executable.suffix.casefold() not in {".exe", ".com"}:
        raise ToolInputError("unsupported_executable")
    return str(executable)


async def _run_process(executable: str, args: list[str], cwd: Path, timeout: float) -> JsonValue:
    loop = asyncio.get_running_loop()
    output = _CommandOutput(loop)
    launch = asyncio.create_task(loop.subprocess_exec(
        lambda: output, executable, *args, cwd=cwd, stdin=DEVNULL, stdout=PIPE, stderr=PIPE,
    ))
    try:
        async with asyncio.timeout(timeout):
            transport, _ = await asyncio.shield(launch)
            try:
                await asyncio.shield(output.closed)
            finally:
                # Closing the transport kills a running child and releases its pipes.
                transport.close()
    except (TimeoutError, asyncio.CancelledError) as error:
        with suppress(OSError):
            # A cancellation during process creation must also collect the launched child.
            transport, _ = await launch
            transport.close()
            await asyncio.shield(output.closed)
        if isinstance(error, asyncio.CancelledError):
            raise
        raise ToolInputError("command_timeout", result=output.result()) from None
    except OSError:
        raise ToolInputError("command_start_failed") from None

    result = output.result()
    if result["exit_code"] != 0:
        raise ToolInputError("command_failed", result=result)
    return result

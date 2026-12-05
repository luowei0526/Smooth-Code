import asyncio
import os
import signal
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from subprocess import DEVNULL, PIPE

from smooth_code.utils.exceptions import TeamError


@dataclass(frozen=True)
class ProcessResult:
    code: int | None
    stdout: bytes
    stderr: bytes
    truncated: bool
    timed_out: bool = False


async def run_process(
    argv: list[str], cwd: Path, env: dict[str, str], *, timeout: float, limit: int,
) -> ProcessResult:
    stdout, stderr = bytearray(), bytearray()

    async def collect(reader: asyncio.StreamReader, result: bytearray) -> bool:
        truncated = False
        while chunk := await reader.read(32768):
            available = limit - len(result)
            result.extend(chunk[:available])
            truncated |= len(chunk) > available
        return truncated

    launch = asyncio.create_task(asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env=env, stdin=DEVNULL, stdout=PIPE, stderr=PIPE,
        **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}),
    ))
    process = None
    try:
        async with asyncio.timeout(timeout):
            process = await asyncio.shield(launch)
            assert process.stdout is not None and process.stderr is not None
            async with asyncio.TaskGroup() as readers:
                output = readers.create_task(collect(process.stdout, stdout))
                errors = readers.create_task(collect(process.stderr, stderr))
            code = await process.wait()
        return ProcessResult(code, bytes(stdout), bytes(stderr), output.result() or errors.result())
    except (TimeoutError, asyncio.CancelledError) as error:
        with suppress(OSError):
            if process is None:
                process = await launch
            await _terminate(process)
        if isinstance(error, TimeoutError):
            return ProcessResult(None, bytes(stdout), bytes(stderr), len(stdout) == limit or len(stderr) == limit, True)
        raise
    except OSError:
        raise TeamError("无法启动子进程。") from None


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        if process.returncode is None:
            root = os.environ.get("SystemRoot", r"C:\Windows")
            with suppress(OSError, TimeoutError):
                killer = await asyncio.create_subprocess_exec(
                    str(Path(root) / "System32" / "taskkill.exe"), "/PID", str(process.pid), "/T", "/F",
                    stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), 3)
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    # Drain any remaining pipe data so process.wait can finish on Windows.
    with suppress(TimeoutError):
        await asyncio.wait_for(process.communicate(), 3)

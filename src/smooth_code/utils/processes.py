import asyncio
import os
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from subprocess import DEVNULL, PIPE


class Capture:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.size = 0
        self.head = bytearray()
        self.tail = bytearray()

    def append(self, chunk: bytes) -> None:
        self.size += len(chunk)
        head_room = self.limit // 2 - len(self.head)
        self.head.extend(chunk[:head_room])
        self.tail.extend(chunk[head_room:])
        del self.tail[:max(0, len(self.tail) - (self.limit - self.limit // 2))]

    def render(self, limit: int | None = None) -> tuple[bytes, bool]:
        limit = self.limit if limit is None else min(limit, self.limit)
        if self.size <= limit:
            return bytes(self.head + self.tail), False
        retained = limit
        while True:
            marker = f"\n[... {self.size - retained} bytes omitted ...]\n".encode("ascii")
            capacity = limit - len(marker)
            if capacity <= 0:
                return bytes((self.head + self.tail)[:limit]), True
            if capacity == retained:
                break
            retained = capacity
        head_size = retained // 2
        tail_size = retained - head_size
        return bytes(self.head[:head_size]) + marker + bytes(self.tail[-tail_size:]), True


@dataclass(frozen=True)
class CapturedProcess:
    code: int | None
    stdout: Capture
    stderr: Capture
    timed_out: bool


# Wait for the controller to install the Windows Job before spawning the program.
_WINDOWS_LAUNCHER = (
    "import subprocess,sys\n"
    "if sys.stdin.buffer.read(1) != b'1': sys.exit(125)\n"
    "try: sys.exit(subprocess.call(sys.argv[1:], stdin=subprocess.DEVNULL))\n"
    "except OSError: sys.exit(125)\n"
)


async def capture_process(
    argv: list[str], cwd: Path, env: dict[str, str] | None, *, timeout: float, limit: int,
) -> CapturedProcess:
    stdout, stderr = Capture(limit), Capture(limit)
    windows = os.name == "nt"
    job = None
    process = None

    async def collect(reader: asyncio.StreamReader, target: Capture) -> None:
        while chunk := await reader.read(32768):
            target.append(chunk)

    launch = asyncio.create_task(asyncio.create_subprocess_exec(
        *([sys.executable, "-I", "-S", "-c", _WINDOWS_LAUNCHER, *argv] if windows else argv),
        cwd=cwd, env=env, stdin=PIPE if windows else DEVNULL, stdout=PIPE, stderr=PIPE,
        **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if windows else {"start_new_session": True}),
    ))
    try:
        async with asyncio.timeout(timeout):
            process = await asyncio.shield(launch)
            if windows:
                from smooth_code.utils.windows_job import WindowsJob

                job = WindowsJob(process.pid)
                assert process.stdin is not None
                process.stdin.write(b"1")
                await process.stdin.drain()
                process.stdin.close()
            assert process.stdout is not None and process.stderr is not None
            async with asyncio.TaskGroup() as readers:
                readers.create_task(collect(process.stdout, stdout))
                readers.create_task(collect(process.stderr, stderr))
            return CapturedProcess(await process.wait(), stdout, stderr, False)
    except (TimeoutError, asyncio.CancelledError, OSError) as error:
        with suppress(OSError, ProcessLookupError):
            if process is None:
                process = await launch
            if job is not None:
                job.terminate()
                job = None
            elif windows:
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        if process is not None:
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(process.communicate(), 3)
        if isinstance(error, TimeoutError):
            return CapturedProcess(process.returncode if process is not None else None, stdout, stderr, True)
        raise
    finally:
        if job is not None:
            job.close()

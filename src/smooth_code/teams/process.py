from dataclasses import dataclass
from pathlib import Path

from smooth_code.utils.exceptions import TeamError
from smooth_code.utils.processes import capture_process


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
    try:
        process = await capture_process(argv, cwd, env, timeout=timeout, limit=limit)
    except OSError:
        raise TeamError("无法启动子进程。") from None
    stdout, out_truncated = process.stdout.render()
    stderr, err_truncated = process.stderr.render()
    return ProcessResult(None if process.timed_out else process.code, stdout, stderr,
                         out_truncated or err_truncated, process.timed_out)

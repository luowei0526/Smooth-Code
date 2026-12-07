import os
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from pydantic import Field, JsonValue

from smooth_code.mcp.secrets import redact, variants
from smooth_code.security.command_guard import command_search_path, is_version_probe, resolve_command
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.sessions import storage
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.processes import capture_process

OUTPUT_BYTES = 64 * 1024
ARCHIVE_BYTES = 4 * 1024 * 1024
ARCHIVE_PREVIEW_BYTES = 8 * 1024
CommandArgument = Annotated[str, Field(max_length=8192)]
_ENVIRONMENT_KEYS = (
    "SystemRoot", "WINDIR", "SystemDrive", "ComSpec", "PATHEXT", "TEMP", "TMP", "TMPDIR",
    "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "LC_CTYPE",
)


def _head_tail(data: bytes, size: int, marker: bytes) -> bytes:
    head = (size - len(marker)) // 2
    tail = size - len(marker) - head
    return data[:head] + marker + data[-tail:]


class CommandArguments(Arguments):
    executable: Annotated[str, Field(min_length=1, max_length=4096)]
    args: Annotated[list[CommandArgument], Field(max_length=128)] = Field(default_factory=list)
    cwd: RelativePath = "."
    timeout_seconds: Annotated[float, Field(gt=0, le=600, allow_inf_nan=False)] = 30.0


def command_tool(workspace: Workspace, *, denylist: frozenset[str] = frozenset(),
                 output: Workspace | None = None, secrets: tuple[str, ...] = ()) -> Tool:
    async def run(args: CommandArguments) -> JsonValue:
        cwd = workspace.directory(args.cwd)
        executable = resolve_command(args.executable, args.args, cwd, denylist, workspace=workspace.root)
        if is_version_probe(args.executable, args.args):
            env = {"SystemRoot": os.environ["SystemRoot"]} if os.name == "nt" and "SystemRoot" in os.environ else {}
            return await _run_process(str(executable), ["-I", "-S", "--version"], executable.parent,
                                      args.timeout_seconds, env=env)
        env = {key: os.environ[key] for key in _ENVIRONMENT_KEYS if key in os.environ}
        env["PATH"] = os.pathsep.join(map(str, command_search_path()))
        options = {"output": output, "secrets": secrets} if output is not None or secrets else {}
        return await _run_process(str(executable), args.args, cwd, args.timeout_seconds, env=env, **options)

    return make_tool(
        "RunCommand", "Run one local program with explicit arguments. The working directory is subject to permissions. "
        "Prefer dedicated tools for file reads and searches, Git status and diffs, and installed Python package versions. "
        "Pass the program and each argument separately. No shell parsing, pipelines or redirection.",
        CommandArguments, run, access=ToolAccess(Operation.COMMAND, "cwd", allow_external_path=True),
    )


async def _run_process(
    executable: str, args: list[str], cwd: Path, timeout: float, *, env: dict[str, str] | None = None,
    output: Workspace | None = None, secrets: tuple[str, ...] = (),
) -> JsonValue:
    try:
        process = await capture_process([executable, *args], cwd, env, timeout=timeout, limit=ARCHIVE_BYTES)
    except OSError:
        raise ToolInputError("command_start_failed") from None

    protected = variants(secrets)
    result: dict[str, JsonValue] = {"exit_code": process.code}
    for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
        raw, truncated = stream.render()
        text = redact(raw.decode("utf-8", errors="replace").replace("\0", "\\0"), protected)
        preview = text.encode("utf-8")
        large = stream.size > OUTPUT_BYTES or len(preview) > OUTPUT_BYTES
        preview_limit = OUTPUT_BYTES
        if large and output is not None:
            preview_limit = ARCHIVE_PREVIEW_BYTES
            path = output.path(f"command_{uuid4().hex}_{name}.txt")
            capped = len(preview) > ARCHIVE_BYTES
            archived = (_head_tail(preview, ARCHIVE_BYTES, b"\n[... archive limit reached ...]\n") if capped else preview)
            storage.atomic_bytes(path, archived.decode("utf-8", errors="ignore").encode("utf-8"),
                                 replace=False)
            result[f"{name}_path"] = output.relative(path)
            result[f"{name}_archive_truncated"] = truncated or capped
        if len(preview) > preview_limit:
            preview = _head_tail(preview, preview_limit, b"\n[... preview omitted ...]\n")
        result[name] = preview.decode("utf-8", errors="replace")
        result[f"{name}_truncated"] = large
    if process.timed_out:
        raise ToolInputError("command_timeout", result=result)
    if process.code != 0:
        raise ToolInputError("command_failed", result=result)
    return result

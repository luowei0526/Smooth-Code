import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from pydantic import Field, JsonValue

from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.schemas import Arguments, RelativePath, make_tool
from smooth_code.tools.search import IgnoreRules
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.processes import capture_process

_MAX_FILE_BYTES = 1024 * 1024
_MAX_PROJECT_BYTES = 16 * 1024 * 1024
_MAX_PROJECT_FILES = 2000
_PYTHON_EXTENSIONS = {".py", ".pyi"}


class PythonFile(Arguments):
    path: RelativePath


class PythonPosition(PythonFile):
    line: Annotated[int, Field(ge=1)]
    column: Annotated[int, Field(ge=1)]


class PythonNavigation:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def tools(self) -> tuple[Tool, Tool, Tool]:
        access = ToolAccess(Operation.READ, "path", allow_external_path=True)
        return (
            make_tool("FindDefinition", "Find Python definitions at a one-based line and column.",
                      PythonPosition, self.definition, access=access),
            make_tool("FindReferences", "Find Python references at a one-based line and column.",
                      PythonPosition, self.references, access=access),
            make_tool("GetDiagnostics", "Report Python syntax diagnostics for one local file.",
                      PythonFile, self.diagnostics, access=access),
        )

    async def definition(self, args: PythonPosition) -> JsonValue:
        return await self._run("definition", args)

    async def references(self, args: PythonPosition) -> JsonValue:
        return await self._run("references", args)

    async def diagnostics(self, args: PythonFile) -> JsonValue:
        return await self._run("diagnostics", args)

    async def _run(self, operation: str, args: PythonFile) -> JsonValue:
        source = self.workspace.file(args.path)
        if source.suffix not in _PYTHON_EXTENSIONS:
            raise ToolInputError("unsupported_language")
        external = not source.is_relative_to(self.workspace.root)
        relative = source.name if external else self.workspace.relative(source)
        with TemporaryDirectory(prefix="smooth-code-navigation-") as temporary:
            root = Path(temporary) / "project"
            self._copy(source, root / relative, required=True)
            if operation != "diagnostics" and not external:
                try:
                    await self._snapshot(root, source, (root / relative).stat().st_size)
                except TimeoutError:
                    raise ToolInputError("navigation_timeout") from None
            values = args.model_dump() | {"path": relative, "operation": operation}
            env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR") if key in os.environ}
            cache = Path(temporary) / "cache"
            env.update(dict.fromkeys(("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CACHE_HOME"), str(cache)))
            try:
                result = await capture_process(
                    [sys.executable, "-I", "-m", "smooth_code.tools.python_worker", json.dumps(values)],
                    root, env, timeout=15, limit=256 * 1024,
                )
            except OSError:
                raise ToolInputError("navigation_unavailable") from None
            if result.timed_out:
                raise ToolInputError("navigation_timeout")
            data, truncated = result.stdout.render()
            if result.code != 0 or truncated:
                raise ToolInputError("navigation_failed")
            try:
                reply = json.loads(data)
            except (ValueError, UnicodeError):
                raise ToolInputError("navigation_failed") from None
            if "error" in reply:
                raise ToolInputError(reply["error"])
            if external:
                for item in reply["diagnostics" if operation == "diagnostics" else "locations"]:
                    item["path"] = self.workspace.display_path(source)
            return reply

    async def _snapshot(self, root: Path, source: Path, total: int) -> None:
        remaining = _MAX_PROJECT_FILES - 1
        rules = IgnoreRules(self.workspace)
        async with asyncio.timeout(15):
            async for path in self.workspace.files(self.workspace.root):
                if path == source or path.suffix not in _PYTHON_EXTENSIONS or rules.ignored(path):
                    continue
                size = self._copy(path, root / self.workspace.relative(path), required=False)
                if size is not None:
                    total += size
                    remaining -= 1
                    if remaining < 0 or total > _MAX_PROJECT_BYTES:
                        raise ToolInputError("navigation_limit")

    def _copy(self, path: Path, destination: Path, *, required: bool) -> int | None:
        try:
            with self.workspace.file(str(path)).open("rb") as handle:
                data = handle.read(_MAX_FILE_BYTES + 1)
            if len(data) > _MAX_FILE_BYTES or b"\0" in data:
                if required:
                    raise ToolInputError("navigation_file_blocked")
                return None
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            return len(data)
        except (OSError, ToolInputError):
            if required:
                raise
            return None

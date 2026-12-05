import sys
from pathlib import Path

from pydantic import JsonValue

from smooth_code.tools.base import ToolInputError


def check_command(executable: JsonValue, argv: JsonValue) -> None:
    if executable not in ("python", "python.exe") or argv not in (["--version"], ["-V"]):
        raise ToolInputError("command_blocked")


def runtime_executable() -> Path:
    return Path(sys.executable).resolve(strict=True)

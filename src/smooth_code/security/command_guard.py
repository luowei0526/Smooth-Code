import os
import shlex
import sys
from pathlib import Path

from pydantic import JsonValue

from smooth_code.tools.base import ToolInputError


_BLOCKED = frozenset({"format", "diskpart", "mkfs", "shutdown", "reboot", "poweroff", "halt"})
_PYTHON_NAMES = ("python", "python.exe")
_WINDOWS_EXTENSIONS = (".exe", ".com")
_BLOCKED_MESSAGE = "此命令在黑名单中，不允许执行！"


def is_version_probe(executable: JsonValue, argv: JsonValue) -> bool:
    return executable in _PYTHON_NAMES and argv in (["--version"], ["-V"])


def command_name(executable: str) -> str:
    name = executable.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if name.endswith((*_WINDOWS_EXTENSIONS, ".bat", ".cmd")):
        return name.rsplit(".", 1)[0]
    return name


def check_command(executable: JsonValue, argv: JsonValue, denylist: frozenset[str]) -> None:
    if (not isinstance(executable, str) or not executable.strip() or "\0" in executable
            or not isinstance(argv, list) or any(not isinstance(arg, str) or "\0" in arg for arg in argv)):
        raise ToolInputError("invalid_arguments")
    name = command_name(executable)
    if name in _BLOCKED or name.startswith("mkfs.") or name in denylist:
        raise ToolInputError("command_blocked", result=_BLOCKED_MESSAGE)


def _recursive_targets(name: str, args: list[str]) -> list[str]:
    if name in ("powershell", "pwsh", "cmd"):
        switches = ("/c", "/k") if name == "cmd" else ("-command", "-c")
        for index, arg in enumerate(args):
            if arg.casefold() not in switches:
                continue
            payload = args[index + 1:]
            if not payload or any(any(char in word for char in "|;&<>$%`\n\r") for word in payload):
                return []
            if len(payload) == 1:
                try:
                    payload = shlex.split(payload[0], posix=False)
                except ValueError:
                    return []
            if not payload:
                return []
            child, *args = [word[1:-1] if len(word) >= 2 and word[0] == word[-1] and word[0] in "\"'"
                            else word for word in payload]
            child = child.casefold()
            if name != "cmd" and child in ("remove-item", "rm", "ri", "del", "erase", "rd", "rmdir"):
                recurse = {"-r", "-rec", "-recu", "-recur", "-recurs", "-recurse"}
                return [word for word in args if not word.startswith("-")] if recurse.intersection(
                    word.casefold() for word in args) else []
            name = child if name == "cmd" and child in ("rd", "rmdir") else ""
            break
        else:
            return []
    if name in ("rd", "rmdir"):
        return [word for word in args if word.casefold() not in ("/s", "/q")] if any(
            word.casefold() == "/s" for word in args) else []
    if name != "rm":
        return []
    recursive = False
    targets = []
    operands = False
    for word in args:
        if not operands and word == "--":
            operands = True
        elif not operands and word.startswith("--"):
            recursive |= len(word) >= 3 and "--recursive".startswith(word)
        elif not operands and word.startswith("-") and word != "-":
            recursive |= "r" in word[1:] or "R" in word[1:]
        else:
            targets.append(word)
    return targets if recursive else []


def check_delete(executable: str, argv: list[str], cwd: Path, workspace: Path) -> None:
    for target in _recursive_targets(command_name(executable), argv):
        if os.name == "nt" and command_name(executable) == "rm" and target.startswith("/"):
            parts = target.strip("/").split("/")
            if parts[:1] == ["cygdrive"]:
                parts = parts[1:]
            if parts and len(parts[0]) == 1 and parts[0].isascii() and parts[0].isalpha():
                target = f"{parts[0]}:/" + "/".join(parts[1:])
        path = Path(os.path.abspath(cwd / target))
        candidates = [path]
        try:
            candidates.append(path.resolve())
        except (OSError, RuntimeError, ValueError):
            pass
        if any(item.parent == item or workspace.is_relative_to(item) for item in candidates):
            raise ToolInputError("command_blocked", result=_BLOCKED_MESSAGE)


def runtime_executable() -> Path:
    return Path(sys.executable).resolve(strict=True)


def command_search_path() -> tuple[Path, ...]:
    return tuple(path for directory in os.get_exec_path() if (path := Path(directory)).is_absolute())


def resolve_command(executable: str, argv: list[str], cwd: Path, denylist: frozenset[str],
                    *, workspace: Path | None = None) -> Path:
    check_command(executable, argv, denylist)
    if workspace is not None:
        check_delete(executable, argv, cwd, workspace)
    if executable in _PYTHON_NAMES:
        # Keep the launcher path for ordinary invocations so virtual environments work.
        candidates = (runtime_executable() if is_version_probe(executable, argv) else Path(sys.executable),)
    else:
        path = Path(executable)
        if path.anchor and not path.is_absolute():
            raise ToolInputError("invalid_arguments")
        explicit = path.is_absolute() or os.sep in executable or bool(os.altsep and os.altsep in executable)
        if explicit:
            candidates = (cwd / path,)
        else:
            names = (executable,)
            if os.name == "nt" and path.suffix.casefold() not in _WINDOWS_EXTENSIONS:
                names = tuple(executable + extension for extension in _WINDOWS_EXTENSIONS)
            candidates = (directory / name for directory in command_search_path() for name in names)

    for candidate in candidates:
        candidate = Path(os.path.abspath(candidate))
        if os.name == "nt" and candidate.suffix.casefold() not in _WINDOWS_EXTENSIONS:
            continue
        try:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_file() or not os.access(resolved, os.X_OK):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        if os.name == "nt" and resolved.suffix.casefold() not in _WINDOWS_EXTENSIONS:
            continue
        check_command(candidate.name, argv, denylist)
        check_command(resolved.name, argv, denylist)
        if workspace is not None:
            check_delete(resolved.name, argv, cwd, workspace)
        return candidate
    raise ToolInputError("command_start_failed")

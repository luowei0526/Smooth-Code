from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import JsonValue


class PermissionMode(StrEnum):
    DEFAULT = "default"
    PLAN = "plan"
    TRUST = "trust"


class Operation(StrEnum):
    PURE = "pure"
    READ = "read"
    REMOTE_READ = "remote_read"
    CREATE = "create"
    WRITE = "write"
    DELETE = "delete"
    COMMAND = "command"
    TEAM = "team"


class Approval(StrEnum):
    ONCE = "once"
    SESSION = "session"
    ALWAYS = "always"
    DENY = "deny"


@dataclass(frozen=True)
class ToolAccess:
    operation: Operation
    path_argument: str | None = None
    output_scope: bool = False
    source: str = "local"
    overwrite_argument: str | None = None
    parallel_safe: bool = False
    allow_external_path: bool = False


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    source: str
    operation: Operation
    target: Path | None
    arguments: dict[str, JsonValue]
    outside_workspace: bool = False
    session_available: bool = False

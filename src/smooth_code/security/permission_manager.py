import asyncio
import hashlib
import json
import os
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import cast

from pydantic import JsonValue

from smooth_code.security.command_guard import check_command, is_version_probe, is_workspace_script, resolve_command
from smooth_code.security.models import Approval, ApprovalRequest, Operation, PermissionMode, ToolAccess
from smooth_code.security.rules import RuleStore
from smooth_code.tools.base import ToolInputError
from smooth_code.tools.workspace import ExternalAccess, Workspace

type Confirmer = Callable[[ApprovalRequest], Awaitable[Approval]]
type ProgramIdentity = tuple[Path, int, int, int, int]
type SessionGrants = set[tuple[str, ProgramIdentity | None]]

approval_wait: ContextVar[Callable[[], AbstractContextManager[None]]] = ContextVar(
    "approval_wait", default=nullcontext,
)


class PermissionManager:
    def __init__(
        self,
        workspace: Workspace | None = None,
        *,
        output_workspace: Workspace | None = None,
        mode: PermissionMode = PermissionMode.DEFAULT,
        rules: RuleStore | None = None,
        confirm: Confirmer | None = None,
        command_denylist: frozenset[str] = frozenset(),
        allow_external_paths: bool = False,
        session_grants: SessionGrants | None = None,
    ) -> None:
        self._workspace = workspace
        self._output_workspace = output_workspace
        self._mode = PermissionMode(mode)
        self._rules = rules
        self._confirm = confirm
        self._command_denylist = command_denylist
        self._allow_external_paths = allow_external_paths
        self._approval_lock = asyncio.Lock()
        self._session_grants = session_grants

    def execution_scope(self, external: ExternalAccess | None) -> AbstractContextManager[None]:
        if external is None:
            return nullcontext()
        assert self._workspace is not None
        return self._workspace.access_external(external)

    async def authorize(
        self, tool: str, access: ToolAccess | None, arguments: dict[str, JsonValue],
    ) -> tuple[dict[str, JsonValue], ExternalAccess | None]:
        if access is None or not isinstance(access.operation, Operation):
            raise ToolInputError("permission_undeclared")

        operation = access.operation
        if operation is Operation.TEAM:
            if (access.source != "local" or access.path_argument is not None or access.output_scope
                    or tool not in ("ProposeTeam", "SendTeamMessage")):
                raise ToolInputError("permission_undeclared")
            return arguments.copy(), None
        if operation is Operation.REMOTE_READ and (
            not access.source.startswith("mcp:") or access.path_argument is not None or access.output_scope
        ):
            raise ToolInputError("permission_undeclared")
        if operation is Operation.COMMAND:
            if tool != "RunCommand" or access.source != "local" or access.path_argument != "cwd" or access.output_scope:
                raise ToolInputError("command_blocked")
            arguments = {"args": [], **arguments}
            check_command(arguments.get("executable"), arguments.get("args"), self._command_denylist)

        effective = arguments.copy()
        scope = self._output_workspace if access.output_scope else self._workspace
        path_argument = access.path_argument
        target = None
        external = None
        if path_argument is not None:
            if scope is None:
                raise ToolInputError("output_unavailable" if access.output_scope else "workspace_unavailable")
            value = arguments.get(path_argument)
            if not isinstance(value, str):
                raise ToolInputError("invalid_path")
            allow_external = (self._allow_external_paths and access.allow_external_path
                              and access.source == "local" and not access.output_scope)
            resolve_target = scope.directory if operation is Operation.COMMAND else scope.path
            target = resolve_target(value, allow_external=allow_external)
            effective[path_argument] = str(target)
            if not target.is_relative_to(scope.root):
                external = ExternalAccess(target, operation is Operation.READ and target.is_dir())
        elif operation not in (Operation.PURE, Operation.REMOTE_READ) or access.output_scope:
            raise ToolInputError("permission_undeclared")

        if operation is Operation.CREATE and access.overwrite_argument is not None:
            overwrite = arguments.get(access.overwrite_argument)
            if not isinstance(overwrite, bool):
                raise ToolInputError("invalid_arguments")
            if overwrite:
                operation = Operation.WRITE

        mutating = operation in (Operation.CREATE, Operation.WRITE, Operation.DELETE, Operation.COMMAND)
        if not mutating and external is None:
            return effective, None
        if scope is None or target is None or path_argument is None or access.output_scope:
            raise ToolInputError("permission_undeclared")

        program = None
        local_script = False
        if operation is Operation.COMMAND:
            executable = cast(str, arguments["executable"])
            argv = cast(list[str], arguments["args"])
            program = resolve_command(executable, argv, target, self._command_denylist, workspace=scope.root)
            mutating = not is_version_probe(executable, argv)
            if mutating:
                effective["executable"] = str(program)
                local_script = (self._mode is PermissionMode.DEFAULT and external is None
                                and is_workspace_script(executable, program, argv, target, scope.root, scope.file))
        if self._mode is PermissionMode.PLAN and mutating:
            raise ToolInputError("permission_plan_read_only")
        local_file_change = access.source == "local" and (
            (operation is Operation.WRITE and tool in ("WriteFile", "EditFile"))
            or (operation is Operation.DELETE and tool == "DeleteFile")
        )
        if self._mode is PermissionMode.TRUST or (
            external is None and (not mutating or operation is Operation.CREATE or local_file_change or local_script)
        ):
            return effective, external
        program_before = _program_identity(program) if program is not None else None
        fingerprint = _fingerprint(scope, tool, access, operation, effective,
                                   program=program_before[0] if program_before is not None else None,
                                   external=external)
        session_key = (fingerprint, program_before)

        def has_grant() -> bool:
            return ((self._session_grants is not None and session_key in self._session_grants)
                    or (self._rules is not None and self._rules.contains(fingerprint)))

        if has_grant():
            return effective, external

        if self._confirm is None:
            raise ToolInputError("permission_confirmation_required")
        before = scope.snapshot(target)

        def check_unchanged() -> None:
            try:
                same_target = resolve_target(value, allow_external=allow_external) == target
                same_target = same_target and scope.snapshot(target) == before
            except (OSError, ToolInputError):
                same_target = False
            if not same_target or (program is not None and _program_identity(program) != program_before):
                raise ToolInputError("permission_target_changed")

        async with self._approval_lock:
            check_unchanged()
            if has_grant():
                return effective, external
            with approval_wait.get()():
                decision = await self._confirm(ApprovalRequest(
                    tool, access.source, operation, target, deepcopy(effective), outside_workspace=external is not None,
                    session_available=self._session_grants is not None,
                ))
            if decision not in (Approval.ONCE, Approval.SESSION, Approval.ALWAYS):
                raise ToolInputError("permission_denied")
            check_unchanged()
            if decision is Approval.SESSION:
                if self._session_grants is None:
                    raise ToolInputError("permission_rule_unavailable")
                self._session_grants.add(session_key)
            elif decision is Approval.ALWAYS:
                if self._rules is None:
                    raise ToolInputError("permission_rule_unavailable")
                try:
                    self._rules.remember(fingerprint)
                except (OSError, sqlite3.Error):
                    raise ToolInputError("permission_rule_unavailable") from None
        return effective, external


def _fingerprint(
    scope: Workspace, tool: str, access: ToolAccess, operation: Operation, arguments: dict[str, JsonValue],
    *, program: Path | None = None, external: ExternalAccess | None = None,
) -> str:
    canonical = arguments.copy()
    if access.path_argument is not None:
        canonical[access.path_argument] = os.path.normcase(str(canonical[access.path_argument]))
    if operation is Operation.COMMAND:
        canonical["executable"] = os.path.normcase(str(canonical["executable"]))
        if external is None:
            canonical.pop("timeout_seconds", None)
        assert program is not None
        canonical["resolved_executable"] = os.path.normcase(str(program))
    data = [2 if external is not None else 1, os.path.normcase(str(scope.root)), access.source, tool, operation, canonical]
    if external is not None:
        data.append(external.descendants)
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode("ascii")).hexdigest()


def _program_identity(path: Path) -> ProgramIdentity:
    try:
        resolved = path.resolve(strict=True)
        info = resolved.stat()
    except (OSError, RuntimeError):
        raise ToolInputError("permission_target_changed") from None
    return resolved, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

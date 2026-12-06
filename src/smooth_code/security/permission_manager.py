import hashlib
import json
import os
import sqlite3
from collections.abc import Awaitable, Callable
from copy import deepcopy

from pydantic import JsonValue

from smooth_code.security.command_guard import check_command
from smooth_code.security.models import Approval, ApprovalRequest, Operation, PermissionMode, ToolAccess
from smooth_code.security.rules import RuleStore
from smooth_code.tools.base import ToolInputError
from smooth_code.tools.workspace import Workspace

type Confirmer = Callable[[ApprovalRequest], Awaitable[Approval]]


class PermissionManager:
    def __init__(
        self,
        workspace: Workspace | None = None,
        *,
        output_workspace: Workspace | None = None,
        mode: PermissionMode = PermissionMode.DEFAULT,
        rules: RuleStore | None = None,
        confirm: Confirmer | None = None,
    ) -> None:
        self._workspace = workspace
        self._output_workspace = output_workspace
        self._mode = PermissionMode(mode)
        self._rules = rules
        self._confirm = confirm

    async def authorize(
        self, tool: str, access: ToolAccess | None, arguments: dict[str, JsonValue],
    ) -> dict[str, JsonValue]:
        if access is None or not isinstance(access.operation, Operation):
            raise ToolInputError("permission_undeclared")

        operation = access.operation
        if operation is Operation.TEAM:
            if (access.source != "local" or access.path_argument is not None or access.output_scope
                    or tool not in ("ProposeTeam", "SendTeamMessage")):
                raise ToolInputError("permission_undeclared")
            return arguments.copy()
        if operation is Operation.REMOTE_READ and (
            not access.source.startswith("mcp:") or access.path_argument is not None or access.output_scope
        ):
            raise ToolInputError("permission_undeclared")
        if operation is Operation.COMMAND:
            if tool != "RunCommand" or access.source != "local" or access.path_argument != "cwd":
                raise ToolInputError("command_blocked")
            check_command(arguments.get("executable"), arguments.get("args"))

        effective = arguments.copy()
        scope = self._output_workspace if access.output_scope else self._workspace
        path_argument = access.path_argument
        target = None
        if path_argument is not None:
            if scope is None:
                raise ToolInputError("output_unavailable" if access.output_scope else "workspace_unavailable")
            value = arguments.get(path_argument)
            if not isinstance(value, str):
                raise ToolInputError("invalid_path")
            target = scope.path(value)
            effective[path_argument] = str(target)
        elif operation not in (Operation.PURE, Operation.REMOTE_READ) or access.output_scope:
            raise ToolInputError("permission_undeclared")

        if operation is Operation.CREATE and access.overwrite_argument is not None:
            overwrite = arguments.get(access.overwrite_argument)
            if not isinstance(overwrite, bool):
                raise ToolInputError("invalid_arguments")
            if overwrite:
                operation = Operation.WRITE

        if operation not in (Operation.CREATE, Operation.WRITE):
            return effective
        if scope is None or target is None or path_argument is None or access.output_scope:
            raise ToolInputError("permission_undeclared")

        fingerprint = _fingerprint(scope, tool, access, operation, effective)
        previously_allowed = self._rules is not None and self._rules.contains(fingerprint)
        if self._mode is PermissionMode.PLAN:
            raise ToolInputError("permission_plan_read_only")
        if previously_allowed or self._mode is PermissionMode.TRUST or operation is Operation.CREATE:
            return effective

        if self._confirm is None:
            raise ToolInputError("permission_confirmation_required")
        before = scope.snapshot(target)
        decision = await self._confirm(ApprovalRequest(tool, access.source, operation, target, deepcopy(effective)))
        if decision not in (Approval.ONCE, Approval.ALWAYS):
            raise ToolInputError("permission_denied")
        if scope.path(value) != target or scope.snapshot(target) != before:
            raise ToolInputError("permission_target_changed")
        if decision is Approval.ALWAYS:
            if self._rules is None:
                raise ToolInputError("permission_rule_unavailable")
            try:
                self._rules.remember(fingerprint)
            except (OSError, sqlite3.Error):
                raise ToolInputError("permission_rule_unavailable") from None
        return effective


def _fingerprint(
    scope: Workspace, tool: str, access: ToolAccess, operation: Operation, arguments: dict[str, JsonValue],
) -> str:
    canonical = arguments.copy()
    if access.path_argument is not None:
        canonical[access.path_argument] = os.path.normcase(str(canonical[access.path_argument]))
    data = [1, os.path.normcase(str(scope.root)), access.source, tool, operation, canonical]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode("ascii")).hexdigest()

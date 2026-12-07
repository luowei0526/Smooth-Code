import sys
from pathlib import Path

from smooth_code.security.command_guard import command_name
from smooth_code.security.models import PermissionMode
from smooth_code.security.permission_manager import Confirmer, PermissionManager, SessionGrants
from smooth_code.security.rules import RuleStore, user_rules_directory
from smooth_code.tools.calculator import CALCULATOR
from smooth_code.tools.commands import command_tool
from smooth_code.tools.files import FileTools
from smooth_code.tools.git_read import GitReadTools
from smooth_code.tools.python_navigation import PythonNavigation
from smooth_code.tools.python_packages import python_package_tool
from smooth_code.tools.registry import ToolRegistry
from smooth_code.tools.search import SearchTools
from smooth_code.tools.workspace import Workspace


def create_tool_registry(
    workspace_root: Path,
    *,
    output_directory: Path | None = None,
    permission_mode: PermissionMode = PermissionMode.DEFAULT,
    confirm: Confirmer | None = None,
    rule_store: RuleStore | None = None,
    session_output: bool = False,
    command_denylist: tuple[str, ...] = (),
    secrets: tuple[str, ...] = (),
    allow_external_paths: bool = True,
    session_grants: SessionGrants | None = None,
) -> ToolRegistry:
    rules = rule_store if rule_store is not None else RuleStore(user_rules_directory())
    protected = (rules.directory, user_rules_directory(), Path(sys.prefix), Path(sys.base_prefix))
    workspace_protected = (*protected, output_directory) if output_directory is not None else protected
    workspace = Workspace(workspace_root, protected=workspace_protected)
    output_workspace = (Workspace(output_directory, protected=protected, session_output=session_output)
                        if output_directory is not None else None)
    files = FileTools(workspace, output_workspace)
    denylist = frozenset(map(command_name, command_denylist))
    permissions = PermissionManager(
        workspace, output_workspace=output_workspace, mode=permission_mode, rules=rules, confirm=confirm,
        command_denylist=denylist, allow_external_paths=allow_external_paths, session_grants=session_grants,
    )
    return ToolRegistry([
        CALCULATOR, *files.tools(), *SearchTools(workspace).tools(), *GitReadTools(workspace).tools(),
        *PythonNavigation(workspace).tools(), python_package_tool(workspace),
        command_tool(workspace, denylist=denylist, output=output_workspace,
                                                         secrets=secrets),
    ], permissions=permissions)

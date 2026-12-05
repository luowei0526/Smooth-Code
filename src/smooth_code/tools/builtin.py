import sys
from pathlib import Path

from smooth_code.security.models import PermissionMode
from smooth_code.security.permission_manager import Confirmer, PermissionManager
from smooth_code.security.rules import RuleStore, user_rules_directory
from smooth_code.tools.calculator import CALCULATOR
from smooth_code.tools.commands import command_tool
from smooth_code.tools.files import FileTools
from smooth_code.tools.registry import ToolRegistry
from smooth_code.tools.workspace import Workspace


def create_tool_registry(
    workspace_root: Path,
    *,
    output_directory: Path | None = None,
    permission_mode: PermissionMode = PermissionMode.DEFAULT,
    confirm: Confirmer | None = None,
    rule_store: RuleStore | None = None,
    session_output: bool = False,
) -> ToolRegistry:
    rules = rule_store if rule_store is not None else RuleStore(user_rules_directory())
    protected = (rules.directory, user_rules_directory(), Path(sys.prefix), Path(sys.base_prefix))
    workspace = Workspace(workspace_root, protected=protected)
    output_workspace = (Workspace(output_directory, protected=protected, session_output=session_output)
                        if output_directory is not None else None)
    files = FileTools(workspace, output_workspace)
    permissions = PermissionManager(workspace, output_workspace=output_workspace, mode=permission_mode,
                                    rules=rules, confirm=confirm)
    return ToolRegistry([CALCULATOR, *files.tools(), command_tool(workspace)], permissions=permissions)

from pathlib import Path

from smooth_code.tools.calculator import CALCULATOR
from smooth_code.tools.commands import command_tool
from smooth_code.tools.files import FileTools
from smooth_code.tools.registry import ToolRegistry
from smooth_code.tools.workspace import Workspace


def create_tool_registry(workspace_root: Path, *, output_directory: Path | None = None) -> ToolRegistry:
    workspace = Workspace(workspace_root)
    output_workspace = Workspace(output_directory) if output_directory is not None else None
    files = FileTools(workspace, output_workspace)
    return ToolRegistry([CALCULATOR, *files.tools(), command_tool(workspace)])

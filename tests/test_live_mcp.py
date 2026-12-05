import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from smooth_code.config import MCPSettings
from smooth_code.llm.base import FunctionCall, ToolCall
from smooth_code.mcp.manager import MCPManager
from smooth_code.mcp.presets import SERVER_NAMES, PresetUnavailable, preset
from smooth_code.mcp.secrets import configured_secrets, credential
from smooth_code.tools.builtin import create_tool_registry

CASES = {
    "context7": ("resolve-library-id", {"libraryName": "react", "query": "React useState basics"}),
    "github": ("get_me", {}),
    "serena": ("read_file", {"relative_path": "sample.py"}),
    "fetch": ("fetch", {"url": "https://docs.python.org/3/library/asyncio.html", "max_length": 600}),
    "git": ("git_status", {"repo_path": "."}),
}


@pytest.mark.parametrize("server", list(CASES))
def test_live_mcp_preset_read_only(pytestconfig, server):
    if not pytestconfig.getoption("--live-mcp"):
        pytest.skip("Use --live-mcp to connect to configured servers.")
    if server == "github" and not credential("GITHUB_PERSONAL_ACCESS_TOKEN"):
        pytest.skip("GitHub MCP requires GITHUB_PERSONAL_ACCESS_TOKEN.")
    if server == "git" and not shutil.which("git"):
        pytest.skip("Git MCP requires git.")

    async def run(workspace):
        registry = create_tool_registry(workspace)
        status = []

        def select(name, root, scratch):
            if name != server:
                raise PresetUnavailable("本次仅验证一个服务")
            return preset(name, root, scratch)

        async def invoke(name, arguments):
            call = ToolCall(id="smoke", function=FunctionCall(name=name, arguments=json.dumps(arguments)))
            return json.loads((await registry.dispatch(call)).content)

        settings = MCPSettings(startup_timeout_seconds=105)
        async with MCPManager(workspace, registry, settings, make_spec=select, secrets=configured_secrets(),
                              report=lambda name, reason: status.append((name, reason))):
            name, parameters = CASES[server]
            result = await invoke("LoadMCP", {"server": SERVER_NAMES[server], "tool_name": [name]})
            loaded = result["result"]["tools"][0]
            assert loaded["ok"], (loaded.get("error"), dict(status).get(SERVER_NAMES[server]))
            reply = await invoke(loaded["call_name"], parameters)
            assert reply["ok"], reply.get("error")
            assert reply["result"].get("text") or reply["result"].get("structured")

    with TemporaryDirectory(prefix="smooth-code-live-mcp-") as directory:
        workspace = Path(directory).resolve()
        (workspace / "sample.py").write_text("value = 42\n", encoding="utf-8")
        if server == "git":
            subprocess.run(["git", "init", "--quiet"], cwd=workspace, capture_output=True, check=True, timeout=15)
        asyncio.run(run(workspace))

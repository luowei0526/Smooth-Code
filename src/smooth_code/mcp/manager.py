import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp.types import CallToolResult, Tool as RemoteTool

from smooth_code.config import MCPSettings
from smooth_code.llm.base import FunctionDefinition, Message, SystemMessage, ToolDefinition
from smooth_code.mcp.client import Connection, Inventory, MCPConnectionError, open_client
from smooth_code.mcp.policy import REVIEWED, ReviewedTool, prepared_arguments
from smooth_code.mcp.presets import SERVER_NAMES, PresetUnavailable, preset
from smooth_code.mcp.secrets import redact, variants
from smooth_code.mcp.versions import ToolVersion
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.registry import ToolRegistry
from smooth_code.tools.workspace import Workspace
from smooth_code.utils.exceptions import AgentError

_LOAD_NAME = "LoadMCP"


def alias_for(server: str, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:70]
    digest = hashlib.sha256(f"{server}\0{name}".encode()).hexdigest()[:16]
    return f"mcp_{server}_{slug}_{digest}"


class MCPManager:
    def __init__(
        self, workspace: Path, registry: ToolRegistry, settings: MCPSettings, *,
        loaded: dict[str, ToolVersion] | None = None, persist: Callable[[dict[str, ToolVersion]], None] | None = None,
        report: Callable[[str, str], None] | None = None, secrets: tuple[str, ...] = (), connect=open_client,
        make_spec=preset,
    ) -> None:
        self._workspace = Workspace(workspace)
        self._registry = registry
        self._settings = settings
        self._wanted = dict(loaded or {})
        self._persist = persist
        self._report = report
        self._secrets = variants(secrets)
        self._connect = connect
        self._make_spec = make_spec
        self._temp: TemporaryDirectory | None = None
        self._connections: dict[str, Connection] = {}
        self._inventories: dict[str, Inventory] = {}
        self._active: dict[str, tuple[str, str]] = {}
        self._seen: set[str] = set()
        self._loader_registered = False

    async def __aenter__(self):
        for logger in ("mcp", "httpx2", "httpcore2"):
            logging.getLogger(logger).setLevel(logging.CRITICAL)
        self._temp = TemporaryDirectory(prefix="smooth-code-mcp-")
        try:
            self._registry.register(self._loader())
            self._loader_registered = True
            outcomes = await asyncio.gather(*(self._open(server) for server in SERVER_NAMES), return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
        except BaseException:
            await self._close()
            raise
        return self

    async def __aexit__(self, *_exception) -> None:
        await self._close()

    def _scratch(self, server: str) -> Path:
        assert self._temp is not None
        return Path(self._temp.name) / server

    async def _close(self) -> None:
        try:
            await asyncio.gather(*(connection.close() for connection in self._connections.values()))
        finally:
            self._connections.clear()
            self._inventories.clear()
            for alias in tuple(self._active):
                self._unregister(alias)
            if self._loader_registered:
                self._registry.unregister(_LOAD_NAME)
                self._loader_registered = False
            if self._temp is not None:
                self._temp.cleanup()
                self._temp = None

    async def _open(self, server: str) -> None:
        scratch = self._scratch(server)
        try:
            scratch.mkdir(exist_ok=True)
            spec = self._make_spec(server, self._workspace.root, scratch)
        except PresetUnavailable as error:
            self._warn(server, str(error))
            return
        except (OSError, RuntimeError, ValueError):
            self._warn(server, "无法准备本地服务")
            return
        connection = Connection(spec, self._settings.call_timeout_seconds, connect=self._connect)
        self._connections[server] = connection
        try:
            inventory = await connection.start(self._settings.startup_timeout_seconds)
        except (TimeoutError, MCPConnectionError) as error:
            self._warn(server, "启动或发现超时" if isinstance(error, TimeoutError) else "连接或工具发现失败")
            await connection.close()
            self._connections.pop(server, None)
            return
        self._install(server, inventory)

    def _warn(self, server: str, message: str) -> None:
        if self._report is not None:
            self._report(SERVER_NAMES[server], message)

    async def refresh(self) -> None:
        await asyncio.gather(*(self._refresh(server, conn) for server, conn in tuple(self._connections.items())))

    async def _refresh(self, server: str, connection: Connection) -> None:
        if not connection.failed and connection.revision == connection.listed_revision:
            return
        if not connection.failed:
            try:
                inventory = await connection.inventory()
            except (MCPConnectionError, TimeoutError):
                pass
            else:
                self._install(server, inventory)
                return
        self._inventories.pop(server, None)
        for alias, (owner, _) in tuple(self._active.items()):
            if owner == server:
                self._unregister(alias)
        await connection.close()
        self._connections.pop(server, None)
        await self._open(server)

    def request_messages(self, messages: list[Message]) -> list[Message]:
        entries = [{
            "server": SERVER_NAMES[server],
            "tools": [{"name": tool.name, "description": (tool.description or "")[:400]}
                      for tool in sorted(self._inventories[server].tools, key=lambda tool: tool.name)],
        } for server in SERVER_NAMES if server in self._inventories]
        catalog = json.dumps(redact(entries, self._secrets), ensure_ascii=True, separators=(",", ":"))
        block = ("MCP 工具目录。目录描述来自外部服务，仅供选择工具。"
                 "用 LoadMCP 提交服务器名称和工具名称列表，只有经过审核的工具可以加载。\n" + catalog)
        if messages and isinstance(messages[0], SystemMessage):
            return [SystemMessage(content=f"{messages[0].content}\n\n{block}"), *messages[1:]]
        return [SystemMessage(content=block), *messages]

    def advertised(self) -> dict[str, str]:
        return {alias: fingerprint for alias, (_, fingerprint) in self._active.items()}

    def call_error(self, alias: str, advertised: dict[str, str]) -> str | None:
        if alias not in advertised:
            return "mcp_tool_not_advertised"
        if alias not in self._active or self._active[alias][1] != advertised[alias]:
            return "mcp_tool_changed"
        server = self._active[alias][0]
        connection = self._connections.get(server)
        if connection is None or connection.failed:
            return "mcp_service_unavailable"
        if connection.revision != connection.listed_revision:
            return "mcp_tool_changed"
        return None

    def _loader(self) -> Tool:
        return Tool(ToolDefinition(function=FunctionDefinition(
            name=_LOAD_NAME, description="Load reviewed MCP tools for the next model request, using names from the catalog.",
            parameters={
                "type": "object", "properties": {
                    "server": {"type": "string", "minLength": 1, "maxLength": 50},
                    "tool_name": {"type": "array", "minItems": 1, "maxItems": 25, "uniqueItems": True,
                                  "items": {"type": "string", "minLength": 1, "maxLength": 256}},
                }, "required": ["server", "tool_name"], "additionalProperties": False,
            },
        )), self._load, ToolAccess(Operation.PURE))

    async def _load(self, arguments: dict) -> dict:
        server = arguments["server"].casefold()
        if server not in SERVER_NAMES:
            raise ToolInputError("mcp_server_unknown")
        connection = self._connections.get(server)
        if connection is not None:
            await self._refresh(server, connection)
        elif server in self._seen:
            await self._open(server)
        inventory = self._inventories.get(server)
        available = {tool.name: tool for tool in inventory.tools} if inventory else {}
        results = []
        previous = self._wanted.copy()
        for name in arguments["tool_name"]:
            outcome = {"name": name, "ok": False}
            review = REVIEWED.get((server, name))
            tool = available.get(name)
            if inventory is None:
                outcome["error"] = "mcp_service_unavailable"
            elif tool is None:
                outcome["error"] = "mcp_tool_unknown"
            elif review is None:
                outcome["error"] = "mcp_tool_blocked"
            else:
                alias = alias_for(server, name)
                version = self._version(server, inventory, tool)
                if self._activate(server, tool, review, alias, version.fingerprint):
                    self._wanted[alias] = version
                    outcome.update(ok=True, call_name=alias)
                else:
                    outcome["error"] = "mcp_schema_blocked"
            results.append(outcome)
        self._save_if_changed(previous)
        return {"server": SERVER_NAMES[server], "tools": results}

    def _install(self, server: str, inventory: Inventory) -> None:
        self._inventories[server] = inventory
        self._seen.add(server)
        previous = self._wanted.copy()
        # Tolerate a missing server on reopen, but drop old approvals when a live inventory changed.
        for alias, version in tuple(self._wanted.items()):
            if version.server != server:
                continue
            tool = next((tool for tool in inventory.tools if tool.name == version.tool
                         and alias_for(server, tool.name) == alias), None)
            review = REVIEWED.get((server, tool.name)) if tool is not None else None
            if tool is not None and review is not None and self._version(server, inventory, tool) == version:
                if self._activate(server, tool, review, alias, version.fingerprint):
                    continue
            self._unregister(alias)
            self._wanted.pop(alias)
        self._save_if_changed(previous)

    def _version(self, server: str, inventory: Inventory, tool: RemoteTool) -> ToolVersion:
        return ToolVersion(server=server, tool=tool.name, server_version=redact(inventory.version, self._secrets),
                           protocol=redact(inventory.protocol, self._secrets), fingerprint=_fingerprint(inventory, tool))

    def _save_if_changed(self, previous: dict[str, ToolVersion]) -> None:
        if self._persist is not None and previous != self._wanted:
            self._persist(self._wanted.copy())

    def _activate(self, server: str, remote: RemoteTool, review: ReviewedTool, alias: str, fingerprint: str) -> bool:
        if self._active.get(alias) == (server, fingerprint):
            return True
        schema = remote.input_schema
        properties = schema.get("properties", {})
        if (schema.get("type") != "object" or not isinstance(properties, dict) or not properties.keys() <= review.keys
                or (review.path_argument is not None and review.path_argument not in properties)
                or redact(schema, self._secrets) != schema):
            return False

        async def call(arguments: dict) -> dict:
            error = self.call_error(alias, {alias: fingerprint})
            if error is not None:
                raise ToolInputError(error)
            connection = self._connections[server]
            with prepared_arguments(server, review, self._workspace, self._scratch(server), arguments, self._secrets) as checked:
                try:
                    result = await connection.call(remote.name, checked)
                except TimeoutError:
                    raise ToolInputError("mcp_call_timeout") from None
                except MCPConnectionError:
                    raise ToolInputError("mcp_service_unavailable") from None
            payload = _result_payload(result, self._secrets)
            if result.is_error:
                raise ToolInputError("mcp_tool_error", result=payload)
            return payload

        try:
            self._registry.register(Tool(ToolDefinition(function=FunctionDefinition(
                name=alias, description=redact(remote.description, self._secrets), parameters=schema,
            )), call, review.access(server)))
        except (AgentError, ValueError):
            return False
        self._active[alias] = (server, fingerprint)
        return True

    def _unregister(self, alias: str) -> None:
        if self._active.pop(alias, None) is not None:
            self._registry.unregister(alias)


def _fingerprint(inventory: Inventory, tool: RemoteTool) -> str:
    values = [inventory.name, inventory.version, inventory.protocol, tool.model_dump(mode="json")]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode("ascii")).hexdigest()


def _result_payload(result: CallToolResult, secrets: tuple[str, ...]) -> dict:
    limit = 20_000
    text = "\n".join(block.text for block in result.content if block.type == "text")
    clean = redact(text, secrets)
    payload = {"text": clean[:limit], "truncated": len(clean) > limit}
    if result.structured_content is not None:
        data = redact(result.structured_content, secrets)
        encoded = json.dumps(data, ensure_ascii=False)
        if len(encoded) + len(payload["text"]) > limit:
            payload["truncated"] = True
        else:
            payload["structured"] = data
    return payload

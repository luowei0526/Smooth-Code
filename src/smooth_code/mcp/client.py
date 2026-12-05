import asyncio
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, Tool

from smooth_code.mcp.presets import ServerSpec


class MCPConnectionError(Exception):
    pass


@dataclass(frozen=True)
class Inventory:
    name: str
    version: str
    protocol: str
    tools: tuple[Tool, ...]


@asynccontextmanager
async def open_client(spec: ServerSpec, notify: Callable[[bool], None]) -> AsyncIterator[Client]:
    async def message(event) -> None:
        if isinstance(event, Exception):
            notify(True)
        elif event.method == "notifications/tools/list_changed":
            notify(False)

    options = {"message_handler": message, "cache": None, "mode": "legacy"}
    if spec.url is not None:
        async with httpx2.AsyncClient(headers=spec.headers, follow_redirects=False, trust_env=False,
                                      timeout=httpx2.Timeout(60.0, connect=10.0)) as http:
            async with Client(streamable_http_client(spec.url, http_client=http), **options) as client:
                yield client
    else:
        assert spec.command is not None
        parameters = StdioServerParameters(command=spec.command, args=list(spec.args), cwd=spec.cwd, env=spec.env)
        with open(os.devnull, "w", encoding="utf-8") as stderr:
            async with Client(stdio_client(parameters, errlog=stderr), **options) as client:
                yield client


async def _list_all(client: Client) -> Inventory:
    tools = {}
    cursor = None
    seen = set()
    while True:
        page = await client.list_tools(cursor=cursor)
        for tool in page.tools:
            if tool.name in tools:
                raise MCPConnectionError("服务返回重复工具名")
            tools[tool.name] = tool
        cursor = page.next_cursor
        if cursor is None:
            break
        if cursor in seen or len(seen) >= 100:
            raise MCPConnectionError("服务分页异常")
        seen.add(cursor)
    info = client.server_info
    return Inventory(info.name if info else "", info.version if info else "", client.protocol_version or "",
                     tuple(tools.values()))


@dataclass
class _Request:
    result: asyncio.Future
    name: str | None = None
    arguments: dict | None = None


class Connection:
    """One task owns each SDK context from entry through teardown."""

    def __init__(self, spec: ServerSpec, call_timeout: float, *, connect=open_client) -> None:
        self._spec = spec
        self._connect = connect
        self._call_timeout = call_timeout
        self._task: asyncio.Task | None = None
        self._queue: asyncio.Queue[_Request] = asyncio.Queue()
        self.revision = 0
        self.listed_revision = -1
        self.failed = False

    async def start(self, timeout: float) -> Inventory:
        ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._worker(ready))
        try:
            async with asyncio.timeout(timeout):
                return await ready
        except (TimeoutError, asyncio.CancelledError):
            await self.close()
            raise

    async def inventory(self) -> Inventory:
        return await self._submit()

    async def call(self, name: str, arguments: dict) -> CallToolResult:
        return await self._submit(name, arguments)

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def _notification(self, failed: bool) -> None:
        self.revision += 1
        self.failed |= failed

    async def _submit(self, name: str | None = None, arguments: dict | None = None):
        if self.failed or self._task is None or self._task.done():
            raise MCPConnectionError("服务连接已断开")
        result = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(_Request(result, name, arguments))
        return await result

    async def _worker(self, ready: asyncio.Future) -> None:
        current = ready
        try:
            async with self._connect(self._spec, self._notification) as client:
                revision = self.revision
                inventory = await _list_all(client)
                self.listed_revision = revision
                if not ready.done():
                    ready.set_result(inventory)
                while True:
                    request = await self._queue.get()
                    current = request.result
                    if current.cancelled():
                        continue
                    try:
                        async with asyncio.timeout(self._call_timeout):
                            if request.name is None:
                                revision = self.revision
                                result = await _list_all(client)
                                self.listed_revision = revision
                            elif self.failed or self.revision != self.listed_revision:
                                raise MCPConnectionError("服务工具定义需要刷新")
                            else:
                                # Low-level call avoids automatic retries against a changed schema.
                                result = await client.session.call_tool(request.name, request.arguments)
                    except TimeoutError:
                        self.failed = True
                        if not current.done():
                            current.set_exception(TimeoutError())
                        break
                    if not current.done():
                        current.set_result(result)
        except TimeoutError:
            if not current.done():
                current.set_exception(TimeoutError())
        except Exception:
            if not current.done():
                current.set_exception(MCPConnectionError("MCP 服务连接或调用失败"))
        finally:
            self.failed = True
            if not current.done():
                current.cancel()
            while not self._queue.empty():
                queued = self._queue.get_nowait().result
                if not queued.done():
                    queued.cancel()

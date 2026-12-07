from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, aclosing, contextmanager
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from smooth_code.config import AgentSettings, ContextSettings
from smooth_code.core.context import Complete, ContextManager
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import (
    AssistantMessage,
    AsyncLLMClient,
    CompletionRequest,
    CompletionResponse,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from smooth_code.llm.tokens import RequestMeasure, TokenCounter, encode_payload
from smooth_code.memory.manager import MemoryManager
from smooth_code.security.models import Operation, PermissionMode
from smooth_code.security.permission_manager import approval_wait
from smooth_code.sessions.journal import SessionJournal
from smooth_code.tools.base import Tool
from smooth_code.tools.output_manager import ToolOutputManager
from smooth_code.tools.registry import ToolRegistry
from smooth_code.utils.exceptions import AgentError, ProtocolError, SessionError, StepLimitError, TurnTimeoutError
from smooth_code.utils.metrics import Metric, observe_metrics, report, track

if TYPE_CHECKING:
    from smooth_code.mcp.manager import MCPManager


class AgentLoop:
    def __init__(
        self, client: AsyncLLMClient, settings: AgentSettings, tools: ToolRegistry | Iterable[Tool], *,
        mcp: MCPManager | None = None, output_manager: ToolOutputManager | None = None,
        context_settings: ContextSettings | None = None, summarize_context: Complete | None = None,
        memory: MemoryManager | None = None, system_prefix: str = "", skill_catalog: str = "",
    ) -> None:
        self._client = client
        self._settings = settings
        self._tools = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        self._mcp = mcp
        self._output_manager = output_manager
        self._context_settings = context_settings or ContextSettings()
        self._summarize_context = summarize_context or client.complete
        self._memory = memory
        self._system_prefix = system_prefix
        self._skill_catalog = skill_catalog

    async def run_turn(
        self,
        prompt: str | None,
        *,
        state: TurnState,
        stream: bool = True,
        on_text: Callable[[int, str], None] | None = None,
        on_reasoning: Callable[[int, str], None] | None = None,
        journal: SessionJournal | None = None,
        system: SystemMessage | None = None,
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
        retry_tool: str | None = None,
        skip_tool: str | None = None,
        team_event: str | None = None,
    ) -> CompletionResponse:
        if state.status is not TurnStatus.READY:
            raise AgentError("请为每一轮任务提供新的 TurnState。")
        if journal is None:
            if prompt is None:
                raise SessionError("恢复任务需要已保存的会话。")
            state.messages.append(UserMessage(content=prompt))
        else:
            if prompt is not None:
                journal.begin(UserMessage(content=prompt), permission_mode, system, team_event=team_event)
            elif not journal.incomplete:
                raise SessionError("该会话没有未完成的任务。")
            else:
                journal.status("running")
            state.messages[:] = journal.messages
            state.steps = journal.accepted_steps
        state.status = TurnStatus.RUNNING
        loop = asyncio.get_running_loop()
        timeout_seconds = self._settings.turn_timeout_seconds
        deadline = None if timeout_seconds is None else loop.time() + timeout_seconds
        timeout = asyncio.timeout_at(deadline)

        def check_deadline() -> None:
            # Cached responses and small tools can finish without yielding to the event loop.
            deadline = timeout.when()
            if deadline is not None and loop.time() >= deadline:
                raise TurnTimeoutError("Agent 单轮任务超时。")

        @contextmanager
        def pause_deadline() -> Iterator[None]:
            check_deadline()
            deadline = timeout.when()
            if deadline is None:
                yield
                return
            started = loop.time()
            timeout.reschedule(None)
            try:
                yield
            finally:
                timeout.reschedule(deadline + (loop.time() - started))

        try:
            with ExitStack() as stack:
                if journal is not None:
                    stack.enter_context(observe_metrics(journal=journal.record_metric))
                outputs = self._output_manager
                if outputs is None:
                    if journal is None:
                        directory = Path(stack.enter_context(TemporaryDirectory(prefix="smooth-code-outputs-")))
                        outputs = ToolOutputManager(directory, summarize=self._client.complete)
                    else:
                        outputs = ToolOutputManager(journal.output_directory, cache_directory=journal.directory)
                outputs.begin_turn()
                context_directory = (journal.directory if journal else
                                     Path(stack.enter_context(TemporaryDirectory(prefix="smooth-code-context-"))))
                wire_measure = getattr(self._client, "measure", None)
                counter = TokenCounter()

                def measure(request: CompletionRequest, stream: bool) -> RequestMeasure:
                    if wire_measure is not None:
                        return wire_measure(request, stream=stream)
                    body = encode_payload(request.model_dump(mode="json", exclude_none=True) | {"stream": stream})
                    return RequestMeasure(body, counter.count(body))

                window = getattr(self._client, "context_window", None)
                summary_tokens = min(8192, getattr(self._client, "max_output_tokens", None) or 8192)
                if window is not None:
                    summary_tokens = min(summary_tokens, max(1, window // 8))
                context = ContextManager(
                    self._context_settings, measure=measure, summarize=self._summarize_context,
                    output_tokens=summary_tokens, directory=context_directory, journal=journal,
                )
                if journal is not None:
                    archive = context.archive_tool()
                    self._tools.register(archive)
                    stack.callback(self._tools.unregister, archive.name)
                with_recall = None
                if self._memory is not None and journal is not None:
                    search = self._memory.search_tool()
                    self._tools.register(search)
                    stack.callback(self._tools.unregister, search.name)
                    recalled = self._memory.recall()

                    def with_recall(request: CompletionRequest) -> CompletionRequest:
                        return MemoryManager.with_recall(request, recalled, measure, stream=stream)

                async with timeout:
                    stack.callback(approval_wait.reset, approval_wait.set(pause_deadline))
                    if journal is not None and prompt is None:
                        await self._recover(journal, state, retry_tool, skip_tool, check_deadline)
                    final = await self._run(state, stream, on_text, on_reasoning, check_deadline, journal, outputs,
                                            context, timeout.when, with_recall)
        except (TimeoutError, TurnTimeoutError) as error:
            if not timeout.expired() and not isinstance(error, TurnTimeoutError):
                state.status = TurnStatus.FAILED
                raise
            state.status = TurnStatus.TIMED_OUT
            raise TurnTimeoutError("Agent 单轮任务超时。") from None
        except (asyncio.CancelledError, KeyboardInterrupt):
            state.status = TurnStatus.CANCELLED
            raise
        except StepLimitError:
            state.status = TurnStatus.STEP_LIMIT
            raise
        except Exception:
            state.status = TurnStatus.FAILED
            raise
        else:
            state.status = TurnStatus.SUCCEEDED
        finally:
            if journal is not None:
                state.messages[:] = journal.messages
                journal.status(state.status.value)
        return final

    async def _run(
        self,
        state: TurnState,
        stream: bool,
        on_text: Callable[[int, str], None] | None,
        on_reasoning: Callable[[int, str], None] | None,
        check_deadline: Callable[[], None],
        journal: SessionJournal | None,
        outputs: ToolOutputManager,
        context: ContextManager,
        deadline: Callable[[], float | None],
        with_recall: Callable[[CompletionRequest], CompletionRequest] | None,
    ) -> CompletionResponse:
        used_ids: set[str] = set()
        for message in state.messages:
            if isinstance(message, AssistantMessage):
                _add_call_ids(message.tool_calls or [], used_ids)
        fresh: tuple[str, ...] = ()
        max_steps = self._settings.max_steps
        while True:
            check_deadline()
            if max_steps is not None and state.steps >= max_steps:
                raise StepLimitError("Agent 已达到最大模型步数，任务未完成。")
            raw = journal.messages if journal is not None else state.messages
            messages = await outputs.project(raw, deadline=deadline(), fresh=fresh)
            advertised = {}
            if self._mcp is not None:
                await self._mcp.refresh()
                advertised = self._mcp.advertised()
            definitions = self._tools.definitions() or None

            def build(history: list[Message]) -> CompletionRequest:
                if self._system_prefix or self._skill_catalog:
                    parts = [self._system_prefix]
                    if history and isinstance(history[0], SystemMessage):
                        parts.append(history[0].content)
                        history = history[1:]
                    parts.append(self._skill_catalog)
                    content = "\n\n".join(part for part in parts if part)
                    history = [SystemMessage(content=content), *history]
                if self._mcp is not None:
                    history = self._mcp.request_messages(history)
                request = CompletionRequest(messages=history, tools=definitions)
                return with_recall(request) if with_recall is not None else request

            request = await context.prepare(messages, build=build, stream=stream)
            check_deadline()
            state.steps += 1
            if journal is not None:
                journal.step = state.steps
            report(Metric(category="agent_step", outcome="started"))
            if stream:
                response = await self._stream(request, state.steps, on_text, on_reasoning, check_deadline)
            else:
                response = await self._client.complete(request)
            check_deadline()
            message = response.message
            if response.finish_reason == "stop" and not message.tool_calls and message.content:
                if journal is not None:
                    message = journal.response(response, context=True)
                    response = response.model_copy(update={"message": message})
                state.messages.append(message)
                return response
            if response.finish_reason != "tool_calls" or not message.tool_calls:
                if journal is not None:
                    journal.response(response, context=False)
                if response.finish_reason == "length":
                    raise AgentError("DeepSeek 达到输出 Token 上限，Agent 回答未完成。")
                raise ProtocolError("DeepSeek 未返回完整回答或有效的工具调用。")

            try:
                _add_call_ids(message.tool_calls, used_ids)
            except ProtocolError:
                if journal is not None:
                    journal.response(response, context=False)
                raise
            if journal is not None:
                state.messages.append(journal.response(response, context=True, mcp_tools=advertised or None))
            if max_steps is not None and state.steps >= max_steps:
                raise StepLimitError("Agent 已达到最大模型步数，任务未完成。")

            async def execute(call: ToolCall) -> ToolMessage:
                check_deadline()
                if journal is not None:
                    return await self._execute_durable(call, journal, check_deadline, advertised=advertised)
                return await self._dispatch(call, advertised)

            results = await self._execute_batch(message.tool_calls, execute)
            check_deadline()
            if journal is None:
                state.messages.append(message)
            state.messages.extend(results)
            fresh = tuple(call.id for call in message.tool_calls)

    def _parallel_safe(self, call: ToolCall) -> bool:
        tool = self._tools.get(call.function.name)
        access = tool.access if tool is not None else None
        return bool(access and access.parallel_safe and access.source == "local"
                    and access.operation in (Operation.PURE, Operation.READ)
                    and not call.function.name.startswith("mcp_"))

    async def _execute_batch(self, calls: list[ToolCall], execute) -> list[ToolMessage]:
        results = []
        for parallel, group in groupby(calls, key=self._parallel_safe):
            if not parallel:
                for call in group:
                    results.append(await execute(call))
                continue
            while chunk := list(islice(group, 4)):
                if len(chunk) == 1:
                    results.append(await execute(chunk[0]))
                    continue
                tasks = [asyncio.create_task(execute(call)) for call in chunk]
                try:
                    results.extend(await asyncio.gather(*tasks))
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
        return results

    async def _dispatch(self, call: ToolCall, advertised: dict[str, str], *, before_execute=None) -> ToolMessage:
        with track("tool", call.function.name) as timing:
            result = self._blocked_mcp(call, advertised) or await self._tools.dispatch(
                call, before_execute=before_execute,
            )
            if json.loads(result.content).get("ok") is True:
                timing.outcome = "succeeded"
            return result

    async def _execute_durable(
        self, call: ToolCall, journal: SessionJournal, check_deadline: Callable[[], None], *,
        advertised: dict[str, str], retry: bool = False,
    ) -> ToolMessage:
        started = False

        def before_execute(tool_call, access, arguments) -> None:
            nonlocal started
            check_deadline()
            journal.before_tool(tool_call, access, arguments)
            check_deadline()
            started = True

        result = await self._dispatch(call, advertised, before_execute=before_execute)
        if retry and not started:
            error = json.loads(result.content).get("error", "tool_not_started")
            raise SessionError(f"重试未开始（{error}），先前调用结果仍未知。")
        return journal.result(result)

    def _blocked_mcp(self, call: ToolCall, advertised: dict[str, str]) -> ToolMessage | None:
        name = call.function.name
        if not name.startswith("mcp_"):
            return None
        if self._mcp is None:
            error = "mcp_service_unavailable"
        else:
            error = self._mcp.call_error(name, advertised)
        if error is None:
            return None
        return ToolMessage(tool_call_id=call.id, content=json.dumps({"ok": False, "error": error}))

    async def _recover(
        self, journal: SessionJournal, state: TurnState, retry: str | None, skip: str | None,
        check_deadline: Callable[[], None],
    ) -> None:
        pending = journal.pending()
        advertised = journal.pending_mcp_tools()
        uncertain = {}
        for call in pending:
            if self._blocked_mcp(call, advertised) is not None:
                continue
            started = journal.started(call.id)
            if started is None:
                continue
            registered = self._tools.get(call.function.name)
            access = registered.access if registered is not None else None
            if not started.replay_safe or access is None or access.operation not in (
                Operation.PURE, Operation.READ, Operation.REMOTE_READ,
            ):
                uncertain[call.id] = started
        if (retry and skip) or (retry or skip) and (retry or skip) not in uncertain:
            raise SessionError("请选择一个确实处于结果未知状态的工具调用 ID。")
        # A decision must target the first blocked call, keeping the original execution order.
        if uncertain:
            first = next(iter(uncertain))
            if (retry or skip) != first:
                call = next(call for call in pending if call.id == first)
                detail = json.dumps({"id": call.id, "tool": call.function.name, "arguments": call.function.arguments},
                                    ensure_ascii=False)
                raise SessionError(f"工具执行结果未知，请核查后使用 --retry-tool 或 --skip-tool。\n{detail}")
        max_steps = self._settings.max_steps
        if pending and max_steps is not None and state.steps >= max_steps:
            raise StepLimitError("Agent 已达到最大模型步数。恢复前请提高或移除 max_steps。")
        for call in pending:
            check_deadline()
            if call.id == skip:
                journal.recovery("skip", call.id)
                message = ToolMessage(tool_call_id=call.id, content='{"ok":false,"error":"tool_outcome_unknown"}')
                state.messages.append(journal.result(message, skipped=uncertain[call.id].fingerprint))
            elif call.id in uncertain and call.id != retry:
                raise SessionError(f"工具执行结果未知，请核查调用 {call.id} 后重试或跳过。")
            else:
                if call.id == retry:
                    journal.recovery("retry", call.id)
                state.messages.append(await self._execute_durable(call, journal, check_deadline,
                                                                  advertised=advertised, retry=call.id == retry))

    async def _stream(
        self,
        request: CompletionRequest,
        step: int,
        on_text: Callable[[int, str], None] | None,
        on_reasoning: Callable[[int, str], None] | None,
        check_deadline: Callable[[], None],
    ) -> CompletionResponse:
        emitted = False
        async with aclosing(self._client.stream(request)) as events:
            async for event in events:
                check_deadline()
                if isinstance(event, CompletionResponse):
                    if not emitted and on_text is not None and event.message.content:
                        on_text(step, event.message.content)
                    return event
                if on_reasoning is not None and event.reasoning_content:
                    on_reasoning(step, event.reasoning_content)
                if on_text is not None and event.content:
                    on_text(step, event.content)
                    emitted = True
        raise ProtocolError("DeepSeek 流式响应缺少完整结果。")

def _add_call_ids(calls: list[ToolCall], used_ids: set[str]) -> None:
    for call in calls:
        if not call.id.strip() or call.id in used_ids:
            raise ProtocolError("DeepSeek 工具调用 ID 为空或重复。")
        used_ids.add(call.id)

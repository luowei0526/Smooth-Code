import asyncio
import json
from collections.abc import Callable, Iterable
from contextlib import aclosing

from smooth_code.config import AgentSettings
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import (
    AssistantMessage,
    AsyncLLMClient,
    CompletionRequest,
    CompletionResponse,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.utils.exceptions import AgentError, ProtocolError, StepLimitError, TurnTimeoutError


class AgentLoop:
    def __init__(self, client: AsyncLLMClient, settings: AgentSettings, tools: Iterable[Tool]) -> None:
        self._client = client
        self._settings = settings
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            name = tool.definition.function.name
            if name in self._tools:
                raise AgentError("Agent 工具名称重复。")
            self._tools[name] = tool

    async def run_turn(
        self,
        prompt: str,
        *,
        state: TurnState,
        stream: bool = True,
        on_text: Callable[[int, str], None] | None = None,
    ) -> CompletionResponse:
        if state.status is not TurnStatus.READY:
            raise AgentError("请为每一轮任务提供新的 TurnState。")
        state.status = TurnStatus.RUNNING
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.turn_timeout_seconds
        timeout = asyncio.timeout_at(deadline)

        def check_deadline() -> None:
            # Cached responses and small tools can finish without yielding to the event loop.
            if loop.time() >= deadline:
                raise TurnTimeoutError("Agent 单轮任务超时。")

        try:
            async with timeout:
                final = await self._run(prompt, state, stream, on_text, check_deadline)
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

        state.status = TurnStatus.SUCCEEDED
        return final

    async def _run(
        self,
        prompt: str,
        state: TurnState,
        stream: bool,
        on_text: Callable[[int, str], None] | None,
        check_deadline: Callable[[], None],
    ) -> CompletionResponse:
        used_ids: set[str] = set()
        for message in state.messages:
            if isinstance(message, AssistantMessage):
                _add_call_ids(message.tool_calls or [], used_ids)
        state.messages.append(UserMessage(content=prompt))

        while True:
            check_deadline()
            request = CompletionRequest(
                messages=state.messages,
                tools=[tool.definition for tool in self._tools.values()] or None,
            )
            state.steps += 1
            if stream:
                response = await self._stream(request, state.steps, on_text, check_deadline)
            else:
                response = await self._client.complete(request)
            check_deadline()
            message = response.message
            if response.finish_reason == "stop" and not message.tool_calls and message.content:
                state.messages.append(message)
                return response
            if response.finish_reason != "tool_calls" or not message.tool_calls:
                if response.finish_reason == "length":
                    raise AgentError("DeepSeek 达到输出 Token 上限，Agent 回答未完成。")
                raise ProtocolError("DeepSeek 未返回完整回答或有效的工具调用。")

            _add_call_ids(message.tool_calls, used_ids)
            if state.steps >= self._settings.max_steps:
                raise StepLimitError("Agent 已达到最大模型步数，任务未完成。")

            results: list[ToolMessage] = []
            for call in message.tool_calls:
                check_deadline()
                results.append(await self._execute(call))
            check_deadline()
            # Publish the assistant message and the whole tool batch together.
            state.messages.extend([message, *results])

    async def _stream(
        self,
        request: CompletionRequest,
        step: int,
        on_text: Callable[[int, str], None] | None,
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
                if on_text is not None and event.content:
                    on_text(step, event.content)
                    emitted = True
        raise ProtocolError("DeepSeek 流式响应缺少完整结果。")

    async def _execute(self, call: ToolCall) -> ToolMessage:
        tool = self._tools.get(call.function.name)
        if tool is None:
            content = _tool_failure("unknown_tool")
        else:
            try:
                arguments = call.function.parse_arguments()
            except ProtocolError:
                content = _tool_failure("invalid_arguments")
            else:
                try:
                    value = await tool.run(arguments)
                    content = json.dumps({"ok": True, "result": value}, ensure_ascii=False, allow_nan=False)
                except ToolInputError as error:
                    content = _tool_failure(error.code)
                except Exception:
                    content = _tool_failure("tool_execution_failed")
        return ToolMessage(content=content, tool_call_id=call.id)


def _add_call_ids(calls: list[ToolCall], used_ids: set[str]) -> None:
    for call in calls:
        if not call.id.strip() or call.id in used_ids:
            raise ProtocolError("DeepSeek 工具调用 ID 为空或重复。")
        used_ids.add(call.id)


def _tool_failure(code: str) -> str:
    return json.dumps({"ok": False, "error": code}, ensure_ascii=False)

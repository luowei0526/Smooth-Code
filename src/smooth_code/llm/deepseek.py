from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterator
from contextlib import aclosing, closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from smooth_code.config import AuthSettings, LLMSettings
from smooth_code.llm.base import (
    AssistantMessage,
    AsyncStreamingCompletion,
    CompletionRequest,
    CompletionResponse,
    ContentDelta,
    StreamEvent,
    StreamingCompletion,
    TokenUsage,
    ToolCall,
)
from smooth_code.llm.tokens import RequestMeasure, TokenCounter, encode_payload
from smooth_code.utils.exceptions import APIError, ProtocolError, RequestError
from smooth_code.utils.metrics import track

logger = logging.getLogger(__name__)


class _DeepSeekRequest:
    def __init__(
        self, auth: AuthSettings, settings: LLMSettings, protected_secrets: tuple[str, ...] = (),
        *, counter: TokenCounter | None = None, purpose: str,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._endpoint = f"{str(auth.base_url).rstrip('/')}/chat/completions"
        self._protected_secrets = protected_secrets
        self.counter = counter if counter is not None else TokenCounter()
        self._purpose = purpose
        self.context_window = settings.context_window
        self.max_output_tokens = settings.max_output_tokens
        if (self.context_window is None and auth.base_url.host == "api.deepseek.com"
                and auth.model in {"deepseek-flash", "deepseek-v4-pro"}):
            self.context_window = 1_000_000

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self._settings.read_timeout, connect=self._settings.connect_timeout)

    def _payload(self, request: CompletionRequest, stream: bool) -> dict:
        payload = request.model_dump(mode="json", exclude_none=True)
        # Chat Completions accepts explicit null for an assistant tool-only message.
        for message in payload["messages"]:
            if message["role"] == "assistant":
                message.setdefault("content", None)
        payload.update(model=self._auth.model, stream=stream)
        max_tokens = payload.pop("max_output_tokens", self._settings.max_output_tokens)
        context_window = self.context_window
        if max_tokens is None and context_window is not None:
            default_reserve = self._default_reserve(request)
            cap = max(1, context_window // 4)
            if cap < default_reserve:
                max_tokens = cap
        if max_tokens is not None:
            if context_window is not None and max_tokens >= context_window:
                raise RequestError("输出 Token 上限必须小于 context_window。")
            payload["max_tokens"] = max_tokens
        if "thinking" in payload:
            payload["thinking"] = {"type": "enabled" if payload["thinking"] else "disabled"}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _default_reserve(request: CompletionRequest) -> int:
        return 8192 if request.thinking is False else 65536

    def measure(self, request: CompletionRequest, *, stream: bool = False) -> RequestMeasure:
        try:
            payload = self._payload(request, stream)
            key = self._auth.api_key.get_secret_value()
            if any(_contains_secret(payload, secret) for secret in (key, *self._protected_secrets) if secret):
                raise RequestError("请求内容包含已配置的 API Key，已取消发送。")
            body = encode_payload(payload)
        except (ValueError, RecursionError):
            raise RequestError("请求数据无法编码为有效的 JSON。") from None
        budget = None
        if self.context_window is not None:
            budget = self.context_window - payload.get("max_tokens", self._default_reserve(request))
        return RequestMeasure(body, self.counter.count(body), budget)

    def _encode(self, request: CompletionRequest, stream: bool) -> tuple[dict[str, str], bytes]:
        measure = self.measure(request, stream=stream)
        logger.info("LLM input_tokens=%d method=%s input_budget=%s",
                    measure.estimate.tokens, measure.estimate.method, measure.input_budget)
        if not measure.fits:
            raise RequestError(f"请求预计使用 {measure.estimate.tokens} Token，"
                               f"超过模型输入预算 {measure.input_budget} Token。")
        key = self._auth.api_key.get_secret_value()
        body = measure.body
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body

    def _retry_delay(self, failure: _RequestFailure, attempt: int, emitted: bool) -> float:
        if emitted:
            raise APIError("DeepSeek 流式响应已中断，已输出的内容可能不完整。") from None
        max_retries = self._settings.max_retries
        if not failure.retryable or attempt == max_retries:
            raise failure.error from None
        logger.warning("%s 正在重试（%d/%d）。", failure.error, attempt + 1, max_retries)
        delay = max(self._settings.retry_base_delay * 2**attempt, failure.retry_after or 0)
        return min(delay, self._settings.retry_max_delay)


class DeepSeekClient(_DeepSeekRequest):
    def __init__(
        self,
        auth: AuthSettings,
        settings: LLMSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        counter: TokenCounter | None = None,
    ) -> None:
        super().__init__(auth, settings, (auth.github_token.get_secret_value(),), counter=counter, purpose="chat")
        self._sleep = sleep
        self._http = httpx.Client(timeout=self._timeout(), follow_redirects=False, transport=transport)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        with closing(self._request(request, stream=False)) as events:
            response = next(events)
        assert isinstance(response, CompletionResponse)
        return response

    def stream(self, request: CompletionRequest) -> StreamingCompletion:
        return self._request(request, stream=True)

    def _request(self, request: CompletionRequest, *, stream: bool) -> Generator[StreamEvent, None, None]:
        headers, body = self._encode(request, stream)
        estimate = self.counter.count(body).tokens
        emitted = False
        for attempt in range(self._settings.max_retries + 1):
            result = None
            with track("llm", self._purpose, attempt=attempt + 1, input_estimate=estimate) as timing:
                try:
                    with self._http.stream("POST", self._endpoint, headers=headers, content=body) as response:
                        if not response.is_success:
                            failure = _status_failure(response)
                        elif stream:
                            for event in _stream_events(response):
                                if isinstance(event, CompletionResponse):
                                    result = event
                                else:
                                    emitted = True
                                    yield event
                        else:
                            result = _parse_completion(response.read())
                except httpx.RequestError as error:
                    failure = _transport_failure(error)
                    result = None
                if result is not None:
                    timing.outcome, timing.usage = "succeeded", result.usage
            if result is not None:
                yield result
                return
            self._sleep(self._retry_delay(failure, attempt, emitted))


class AsyncDeepSeekClient(_DeepSeekRequest):
    def __init__(
        self,
        auth: AuthSettings,
        settings: LLMSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        record_attempt: Callable[[bytes, int], None] | None = None,
        protected_secrets: tuple[str, ...] = (),
        counter: TokenCounter | None = None,
        purpose: str = "agent",
    ) -> None:
        super().__init__(auth, settings, protected_secrets, counter=counter, purpose=purpose)
        self._sleep = sleep
        self._record_attempt = record_attempt
        self._http = httpx.AsyncClient(timeout=self._timeout(), follow_redirects=False, transport=transport)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exception: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        async with aclosing(self._request(request, stream=False)) as events:
            response = await anext(events)
        assert isinstance(response, CompletionResponse)
        return response

    def stream(self, request: CompletionRequest) -> AsyncStreamingCompletion:
        return self._request(request, stream=True)

    async def _request(self, request: CompletionRequest, *, stream: bool) -> AsyncGenerator[StreamEvent, None]:
        headers, body = self._encode(request, stream)
        estimate = self.counter.count(body).tokens
        emitted = False
        for attempt in range(self._settings.max_retries + 1):
            if self._record_attempt is not None:
                self._record_attempt(body, attempt + 1)
            result = None
            with track("llm", self._purpose, attempt=attempt + 1, input_estimate=estimate) as timing:
                try:
                    async with self._http.stream("POST", self._endpoint, headers=headers, content=body) as response:
                        if not response.is_success:
                            failure = _status_failure(response)
                        elif stream:
                            async with aclosing(_async_stream_events(response)) as events:
                                async for event in events:
                                    if isinstance(event, CompletionResponse):
                                        result = event
                                    else:
                                        emitted = True
                                        yield event
                        else:
                            result = _parse_completion(await response.aread())
                except httpx.RequestError as error:
                    failure = _transport_failure(error)
                    result = None
                if result is not None:
                    timing.outcome, timing.usage = "succeeded", result.usage
            if result is not None:
                yield result
                return
            await self._sleep(self._retry_delay(failure, attempt, emitted))


def _contains_secret(value: object, key: str) -> bool:
    if isinstance(value, str):
        return key in value
    if isinstance(value, list):
        return any(_contains_secret(item, key) for item in value)
    if isinstance(value, dict):
        return any(key in name or _contains_secret(item, key) for name, item in value.items())
    return False


@dataclass(frozen=True)
class _RequestFailure:
    error: APIError
    retryable: bool
    retry_after: float | None = None


def _status_failure(response: httpx.Response) -> _RequestFailure:
    status = response.status_code
    descriptions = {
        400: "请求格式无效",
        401: "认证失败，请检查 auth.json 中的 API Key",
        402: "账户余额不足",
        403: "访问被拒绝",
        408: "请求超时",
        422: "请求参数无效",
        429: "请求达到速率限制",
    }
    fallback = "服务暂时不可用" if 500 <= status < 600 else "请求失败"
    error = APIError(f"DeepSeek API（HTTP {status}）{descriptions.get(status, fallback)}。", status_code=status)
    return _RequestFailure(
        error,
        status in (408, 429) or 500 <= status < 600,
        _retry_after(response.headers.get("Retry-After")),
    )


def _transport_failure(error: httpx.RequestError) -> _RequestFailure:
    if isinstance(error, httpx.TimeoutException):
        return _RequestFailure(APIError("DeepSeek API 请求超时。"), True)
    if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError)):
        return _RequestFailure(APIError("连接 DeepSeek API 时发生网络错误。"), True)
    return _RequestFailure(APIError("DeepSeek API 请求失败。"), False)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            seconds = (date.astimezone(UTC) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _json_object(data: str | bytes) -> dict:
    try:
        obj = json.loads(data)
    except (ValueError, RecursionError):
        raise ProtocolError("DeepSeek API 返回了无效的 JSON。") from None
    if not isinstance(obj, dict):
        raise ProtocolError("DeepSeek API 返回了无效的 JSON 对象。")
    if obj.get("error") is not None:
        raise APIError("DeepSeek API 报告生成失败。")
    return obj


def _parse_completion(data: bytes) -> CompletionResponse:
    obj = _json_object(data)
    try:
        (choice,) = obj["choices"]
        if choice["index"] != 0:
            raise ValueError
        return CompletionResponse.model_validate(
            {
                "id": obj["id"],
                "model": obj["model"],
                "message": choice["message"],
                "finish_reason": choice["finish_reason"],
                "usage": obj.get("usage"),
            }
        )
    except (ValueError, KeyError, TypeError):
        raise ProtocolError("DeepSeek API 返回了无效的对话响应。") from None


class _FunctionDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None


class _ToolDelta(BaseModel):
    model_config = ConfigDict(strict=True)

    index: int = Field(ge=0)
    id: str | None = None
    type: str | None = None
    function: _FunctionDelta | None = None


class _MessageDelta(ContentDelta):
    tool_calls: list[_ToolDelta] | None = None


class _Choice(BaseModel):
    index: int
    delta: _MessageDelta
    finish_reason: str | None = None


class _Chunk(BaseModel):
    id: str
    model: str
    choices: list[_Choice]
    usage: TokenUsage | None = None


@dataclass
class _ToolParts:
    id: str | None = None
    name: str | None = None
    arguments: list[str] = field(default_factory=list)

    def append(self, delta: _ToolDelta) -> None:
        if delta.type not in (None, "function"):
            raise ProtocolError("DeepSeek 流式响应包含无法识别的工具类型。")
        if delta.id is not None:
            self.id = delta.id
        if delta.function is not None:
            if delta.function.name is not None:
                self.name = delta.function.name
            if delta.function.arguments is not None:
                self.arguments.append(delta.function.arguments)

    def build(self) -> ToolCall:
        return ToolCall.model_validate({
            "id": self.id,
            "function": {"name": self.name, "arguments": "".join(self.arguments)},
        })


class _StreamParser:
    def __init__(self) -> None:
        self._event = ""
        self._data: list[str] = []
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tools: dict[int, _ToolParts] = {}
        self._latest: _Chunk | None = None
        self._usage: TokenUsage | None = None
        self._finish_reason: str | None = None

    def feed(self, line: str) -> StreamEvent | None:
        if line:
            name, _, value = line.partition(":")
            if name == "data":
                self._data.append(value.removeprefix(" "))
            elif name == "event":
                self._event = value.removeprefix(" ")
            return None
        event, self._event = self._event, ""
        data = "\n".join(self._data)
        self._data.clear()
        if event == "error":
            raise APIError("DeepSeek API 报告流式生成失败。")
        if not data.strip():
            return None
        try:
            if data.strip() == "[DONE]":
                return self._completion()
            return self._chunk(_Chunk.model_validate(_json_object(data)))
        except ValidationError:
            raise ProtocolError("DeepSeek API 返回了无效的流式数据。") from None

    def _completion(self) -> CompletionResponse:
        if self._latest is None or self._finish_reason is None:
            raise ProtocolError("DeepSeek 流式响应缺少结束信息。")
        message = AssistantMessage(
            content="".join(self._content) if self._content else None,
            reasoning_content="".join(self._reasoning) if self._reasoning else None,
            tool_calls=[self._tools[index].build() for index in sorted(self._tools)] or None,
        )
        return CompletionResponse(
            id=self._latest.id, model=self._latest.model, message=message,
            finish_reason=self._finish_reason, usage=self._usage,
        )

    def _chunk(self, chunk: _Chunk) -> ContentDelta | None:
        self._latest = chunk
        if chunk.usage is not None:
            self._usage = chunk.usage
        if not chunk.choices:
            return None
        if len(chunk.choices) != 1 or chunk.choices[0].index != 0:
            raise ProtocolError("DeepSeek 流式响应包含无效的对话选项。")
        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            self._finish_reason = choice.finish_reason
        delta = choice.delta
        if delta.content is not None:
            self._content.append(delta.content)
        if delta.reasoning_content is not None:
            self._reasoning.append(delta.reasoning_content)
        for tool in delta.tool_calls or ():
            self._tools.setdefault(tool.index, _ToolParts()).append(tool)
        if delta.content or delta.reasoning_content:
            return ContentDelta(content=delta.content, reasoning_content=delta.reasoning_content)
        return None


def _stream_events(response: httpx.Response) -> Iterator[StreamEvent]:
    parser = _StreamParser()
    for line in response.iter_lines():
        event = parser.feed(line)
        if event is not None:
            yield event
            if isinstance(event, CompletionResponse):
                return
    raise ProtocolError("DeepSeek 流式响应提前结束，未收到 [DONE]。")


async def _async_stream_events(response: httpx.Response) -> AsyncGenerator[StreamEvent, None]:
    parser = _StreamParser()
    async for line in response.aiter_lines():
        event = parser.feed(line)
        if event is not None:
            yield event
            if isinstance(event, CompletionResponse):
                return
    raise ProtocolError("DeepSeek 流式响应提前结束，未收到 [DONE]。")

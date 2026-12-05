import json
import logging
import math
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from smooth_code.config import AuthSettings, LLMSettings
from smooth_code.llm.base import (
    AssistantMessage,
    CompletionRequest,
    CompletionResponse,
    ContentDelta,
    StreamEvent,
    StreamingCompletion,
    TokenUsage,
    ToolCall,
)
from smooth_code.utils.exceptions import APIError, ProtocolError, RequestError

logger = logging.getLogger(__name__)


class DeepSeekClient:
    def __init__(
        self,
        auth: AuthSettings,
        settings: LLMSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._sleep = sleep
        self._endpoint = f"{str(auth.base_url).rstrip('/')}/chat/completions"
        self._http = httpx.Client(
            timeout=httpx.Timeout(settings.read_timeout, connect=settings.connect_timeout),
            follow_redirects=False,
            transport=transport,
        )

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

    def _payload(self, request: CompletionRequest, stream: bool) -> dict:
        payload = request.model_dump(mode="json", exclude_none=True)
        # Chat Completions accepts explicit null for an assistant tool-only message.
        for message in payload["messages"]:
            if message["role"] == "assistant":
                message.setdefault("content", None)
        payload.update(model=self._auth.model, stream=stream)
        max_tokens = payload.pop("max_output_tokens", self._settings.max_output_tokens)
        context_window = self._settings.context_window
        if max_tokens is not None:
            if context_window is not None and max_tokens >= context_window:
                raise RequestError("输出 Token 上限必须小于 context_window。")
            payload["max_tokens"] = max_tokens
        if "thinking" in payload:
            payload["thinking"] = {"type": "enabled" if payload["thinking"] else "disabled"}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _request(self, request: CompletionRequest, *, stream: bool) -> Generator[StreamEvent, None, None]:
        key = self._auth.api_key.get_secret_value()
        try:
            payload = self._payload(request, stream)
            if _contains_secret(payload, key):
                raise RequestError("请求内容包含已配置的 API Key，已取消发送。")
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError):
            raise RequestError("请求数据无法编码为有效的 JSON。") from None

        max_retries = self._settings.max_retries
        emitted = False
        for attempt in range(max_retries + 1):
            retry_after = None
            result = None
            try:
                with self._http.stream(
                    "POST",
                    self._endpoint,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    content=body,
                ) as response:
                    if response.is_success:
                        if stream:
                            for event in _stream_events(response):
                                if isinstance(event, CompletionResponse):
                                    result = event
                                else:
                                    emitted = True
                                    yield event
                        else:
                            result = _parse_completion(response.read())
                    else:
                        error, retryable = _status_failure(response.status_code)
                        retry_after = _retry_after(response.headers.get("Retry-After"))
            except httpx.TimeoutException:
                error, retryable = APIError("DeepSeek API 请求超时。"), True
            except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError):
                error, retryable = APIError("连接 DeepSeek API 时发生网络错误。"), True
            except httpx.RequestError:
                error, retryable = APIError("DeepSeek API 请求失败。"), False
            else:
                if result is not None:
                    yield result
                    return

            if emitted:
                raise APIError("DeepSeek 流式响应已中断，已输出的内容可能不完整。") from None
            if not retryable or attempt == max_retries:
                raise error from None
            logger.warning("%s 正在重试（%d/%d）。", error, attempt + 1, max_retries)
            delay = max(self._settings.retry_base_delay * 2**attempt, retry_after or 0)
            self._sleep(min(delay, self._settings.retry_max_delay))


def _contains_secret(value: object, key: str) -> bool:
    if isinstance(value, str):
        return key in value
    if isinstance(value, list):
        return any(_contains_secret(item, key) for item in value)
    if isinstance(value, dict):
        return any(key in name or _contains_secret(item, key) for name, item in value.items())
    return False


def _status_failure(status: int) -> tuple[APIError, bool]:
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
    return error, status in (408, 429) or 500 <= status < 600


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


def _sse_data(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    event = ""
    data: list[str] = []
    for line in lines:
        if not line:
            if data or event == "error":
                yield event, "\n".join(data)
            event, data = "", []
            continue
        name, _, value = line.partition(":")
        if name == "data":
            data.append(value.removeprefix(" "))
        elif name == "event":
            event = value.removeprefix(" ")


def _stream_events(response: httpx.Response) -> Iterator[StreamEvent]:
    content: list[str] = []
    reasoning: list[str] = []
    tools: dict[int, _ToolParts] = {}
    latest: _Chunk | None = None
    usage = None
    finish_reason = None
    try:
        for event, data in _sse_data(response.iter_lines()):
            if event == "error":
                raise APIError("DeepSeek API 报告流式生成失败。")
            if not data.strip():
                continue
            if data.strip() == "[DONE]":
                if latest is None or finish_reason is None:
                    raise ProtocolError("DeepSeek 流式响应缺少结束信息。")
                message = AssistantMessage(
                    content="".join(content) if content else None,
                    reasoning_content="".join(reasoning) if reasoning else None,
                    tool_calls=[tools[index].build() for index in sorted(tools)] or None,
                )
                yield CompletionResponse(
                    id=latest.id, model=latest.model, message=message, finish_reason=finish_reason, usage=usage
                )
                return

            latest = _Chunk.model_validate(_json_object(data))
            if latest.usage is not None:
                usage = latest.usage
            if not latest.choices:
                continue
            if len(latest.choices) != 1 or latest.choices[0].index != 0:
                raise ProtocolError("DeepSeek 流式响应包含无效的对话选项。")
            choice = latest.choices[0]
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta.content is not None:
                content.append(delta.content)
            if delta.reasoning_content is not None:
                reasoning.append(delta.reasoning_content)
            for tool in delta.tool_calls or ():
                tools.setdefault(tool.index, _ToolParts()).append(tool)
            if delta.content or delta.reasoning_content:
                yield ContentDelta(content=delta.content, reasoning_content=delta.reasoning_content)
    except ValidationError:
        raise ProtocolError("DeepSeek API 返回了无效的流式数据。") from None
    raise ProtocolError("DeepSeek 流式响应提前结束，未收到 [DONE]。")

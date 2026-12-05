import json
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, JsonValue, PositiveInt

from smooth_code.utils.exceptions import ProtocolError


class FunctionCall(BaseModel):
    name: str = Field(min_length=1)
    arguments: str

    def parse_arguments(self) -> dict[str, JsonValue]:
        try:
            # Reject Python's non-standard NaN and Infinity JSON extensions.
            arguments = json.loads(self.arguments, parse_constant=_invalid_json_constant)
        except (ValueError, RecursionError):
            raise ProtocolError("工具调用参数不是有效的 JSON 对象。") from None
        if not isinstance(arguments, dict):
            raise ProtocolError("工具调用参数不是有效的 JSON 对象。")
        return arguments


def _invalid_json_constant(value: str) -> None:
    raise ValueError(value)


class ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: FunctionCall


class FunctionDefinition(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    description: str | None = None
    parameters: dict[str, JsonValue] | None = None


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: str


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None


class ToolMessage(BaseModel):
    role: Literal["tool"] = "tool"
    content: str
    tool_call_id: str = Field(min_length=1)


type Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")
]


class NamedFunction(BaseModel):
    name: str


class NamedToolChoice(BaseModel):
    type: Literal["function"] = "function"
    function: NamedFunction


class CompletionRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    tools: list[ToolDefinition] | None = Field(default=None, min_length=1)
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None
    thinking: bool | None = None
    max_output_tokens: Annotated[PositiveInt, Field(strict=True)] | None = None
    response_format: dict[Literal["type"], Literal["json_object"]] | None = None


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    prompt_cache_hit_tokens: int | None = Field(default=None, ge=0)
    prompt_cache_miss_tokens: int | None = Field(default=None, ge=0)


class CompletionResponse(BaseModel):
    id: str
    model: str
    message: AssistantMessage
    finish_reason: str
    usage: TokenUsage | None = None


class ContentDelta(BaseModel):
    content: str | None = None
    reasoning_content: str | None = None


type StreamEvent = ContentDelta | CompletionResponse


class StreamingCompletion(Iterator[StreamEvent], Protocol):
    def close(self) -> None: ...


class LLMClient(Protocol):
    def complete(self, request: CompletionRequest) -> CompletionResponse: ...

    def stream(self, request: CompletionRequest) -> StreamingCompletion: ...


class AsyncStreamingCompletion(AsyncIterator[StreamEvent], Protocol):
    async def aclose(self) -> None: ...


class AsyncLLMClient(Protocol):
    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...

    def stream(self, request: CompletionRequest) -> AsyncStreamingCompletion: ...

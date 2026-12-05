import json
from contextlib import closing

import httpx
import pytest

from smooth_code.config import LLMSettings
from smooth_code.llm.base import (
    AssistantMessage,
    CompletionRequest,
    CompletionResponse,
    ContentDelta,
    FunctionDefinition,
    SystemMessage,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from smooth_code.llm.deepseek import DeepSeekClient
from smooth_code.utils.exceptions import APIError, ProtocolError, RequestError

USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def request() -> CompletionRequest:
    return CompletionRequest(messages=[UserMessage(content="你好")])


def completion(message=None, finish="stop"):
    return {
        "id": "completion-1",
        "model": "deepseek-flash",
        "choices": [{"index": 0, "message": message or {"role": "assistant", "content": "你好"},
                     "finish_reason": finish}],
        "usage": USAGE,
    }


def chunk(delta, finish=None, usage=None):
    return {
        "id": "completion-1",
        "model": "deepseek-flash",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": usage,
    }


def sse(*chunks, done=True):
    lines = [": heartbeat\r\n\r\n", "data: \r\n\r\n"]
    lines.extend(f"data: {json.dumps(item, ensure_ascii=False)}\r\n\r\n" for item in chunks)
    if done:
        lines.append("data: [DONE]\r\n\r\n")
    return "".join(lines).encode("utf-8")


def test_non_streaming_tool_call_and_message_history(auth):
    seen = []
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"n":5}'}}

    def handle(http_request):
        assert http_request.url == "https://api.deepseek.com/chat/completions"
        assert http_request.headers["Authorization"] == f"Bearer {auth.api_key.get_secret_value()}"
        assert auth.api_key.get_secret_value().encode() not in http_request.content
        seen.append(json.loads(http_request.content))
        if len(seen) == 1:
            message = {"role": "assistant", "content": None, "reasoning_content": "先查结果", "tool_calls": [tool_call]}
            return httpx.Response(200, json=completion(message, "tool_calls"))
        return httpx.Response(200, json=completion())

    messages = [SystemMessage(content="用中文回答"), UserMessage(content="查询数字")]
    tools = [ToolDefinition(function=FunctionDefinition(name="lookup", parameters={"type": "object"}))]
    settings = LLMSettings(context_window=1024, max_output_tokens=64)
    with DeepSeekClient(auth, settings, transport=httpx.MockTransport(handle)) as client:
        first = client.complete(CompletionRequest(messages=messages, tools=tools, thinking=True))
        assert first.finish_reason == "tool_calls"
        call = first.message.tool_calls[0]
        assert call.function.parse_arguments() == {"n": 5}
        history = [*messages, first.message, ToolMessage(content="5", tool_call_id=call.id)]
        response = client.complete(CompletionRequest(messages=history, tools=tools, max_output_tokens=80))

    assert response.message.content == "你好"
    assert response.usage.total_tokens == 10
    assert [message["role"] for message in seen[1]["messages"]] == ["system", "user", "assistant", "tool"]
    assistant, tool = seen[1]["messages"][2:]
    assert assistant == {"role": "assistant", "content": None, "reasoning_content": "先查结果", "tool_calls": [tool_call]}
    assert tool["tool_call_id"] == "call_1"
    assert seen[0]["thinking"] == {"type": "enabled"}
    assert seen[0]["tools"][0]["function"]["name"] == "lookup"
    assert seen[0]["max_tokens"] == 64
    assert seen[1]["max_tokens"] == 80
    assert seen[0]["stream"] is False
    assert "stream_options" not in seen[0]


def test_streaming_aggregates_text_reasoning_and_parallel_tools(auth):
    parts = sse(
        chunk({"role": "assistant", "reasoning_content": "查找"}),
        chunk({"content": "你好", "tool_calls": [
            {"index": 1, "id": "b", "type": "function", "function": {"name": "second", "arguments": '{"b":'}},
            {"index": 0, "id": "a", "type": "function", "function": {"name": "first", "arguments": '{"a":'}},
        ]}),
        chunk({"content": "！", "tool_calls": [
            {"index": 0, "function": {"arguments": "1}"}},
            {"index": 1, "function": {"arguments": "2}"}},
        ]}),
        chunk({}, "tool_calls", USAGE),
    )

    def handle(http_request):
        payload = json.loads(http_request.content)
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        assert "max_tokens" not in payload
        return httpx.Response(200, content=parts, headers={"Content-Type": "text/event-stream"})

    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(handle)) as client:
        events = list(client.stream(request()))

    assert all(isinstance(event, ContentDelta) for event in events[:-1])
    assert [event.content for event in events[:-1]] == [None, "你好", "！"]
    assert isinstance(events[-1], CompletionResponse)
    final = events[-1]
    assert final.message.content == "你好！"
    assert final.message.reasoning_content == "查找"
    assert final.finish_reason == "tool_calls"
    assert final.usage.total_tokens == 10
    assert [call.id for call in final.message.tool_calls] == ["a", "b"]
    assert [call.function.parse_arguments() for call in final.message.tool_calls] == [{"a": 1}, {"b": 2}]


@pytest.mark.parametrize("stream", [False, True])
def test_retries_with_backoff_retry_after_and_limit(auth, stream):
    failures = iter([429, 502, 503])
    waits = []

    def handle(_request):
        status = next(failures)
        headers = {"Retry-After": "50"} if status == 429 else {}
        return httpx.Response(status, headers=headers)

    settings = LLMSettings(retry_max_delay=5)
    with DeepSeekClient(auth, settings, transport=httpx.MockTransport(handle), sleep=waits.append) as client:
        with pytest.raises(APIError) as failure:
            if stream:
                list(client.stream(request()))
            else:
                client.complete(request())

    assert failure.value.status_code == 503
    assert waits == [5, 2]


@pytest.mark.parametrize("failure_type", [httpx.ReadTimeout, httpx.ConnectError])
def test_transport_failure_can_recover(auth, failure_type):
    retries = []

    def handle(http_request):
        if not retries:
            raise failure_type("raw diagnostics", request=http_request)
        return httpx.Response(200, json=completion())

    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(handle), sleep=retries.append) as client:
        assert client.complete(request()).message.content == "你好"
    assert retries == [1]


class InterruptedStream(httpx.SyncByteStream):
    def __iter__(self):
        yield sse(chunk({"content": "partial"}), done=False)
        raise httpx.ReadError("raw diagnostics")

    def close(self):
        self.closed = True


def test_stream_interruption_after_output_is_not_retried(auth):
    transport_stream = InterruptedStream()
    calls = []

    def handle(http_request):
        calls.append(http_request)
        return httpx.Response(200, stream=transport_stream)

    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(handle)) as client:
        with closing(client.stream(request())) as events:
            assert next(events).content == "partial"
            with pytest.raises(APIError, match="已中断"):
                next(events)
    assert len(calls) == 1
    assert transport_stream.closed


@pytest.mark.parametrize("data", [b"data: [DONE]\n\n", b"data: broken\n\n", sse(chunk({}, "stop"), done=False)])
def test_invalid_and_truncated_streams(auth, data):
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=data))
    with DeepSeekClient(auth, LLMSettings(), transport=transport) as client:
        with pytest.raises(ProtocolError):
            list(client.stream(request()))


@pytest.mark.parametrize("stream", [False, True])
def test_provider_error_in_successful_http_response(auth, stream):
    secret = auth.api_key.get_secret_value()
    document = {"error": {"message": secret}}
    response = httpx.Response(200, content=sse(document, done=False)) if stream else httpx.Response(200, json=document)
    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(lambda _request: response)) as client:
        with pytest.raises(APIError, match="生成失败") as failure:
            if stream:
                list(client.stream(request()))
            else:
                client.complete(request())
    assert secret not in str(failure.value)


@pytest.mark.parametrize("status", [302, 400, 401, 402, 422])
def test_permanent_errors_keep_provider_diagnostics_private(auth, caplog, status):
    key = auth.api_key.get_secret_value()
    calls = []

    def handle(http_request):
        calls.append(http_request)
        return httpx.Response(status, text=key, headers={"Location": "https://example.com"})

    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(APIError) as failure:
            client.complete(request())
    assert failure.value.status_code == status
    assert len(calls) == 1
    assert key not in str(failure.value)
    assert key not in caplog.text
    assert key not in repr(auth)


def test_key_in_prompt_is_rejected_before_sending(auth):
    def handle(_request):
        pytest.fail("credential must never appear in a request body")

    prompt = CompletionRequest(messages=[UserMessage(content=f"Echo {auth.api_key.get_secret_value()}")])
    with DeepSeekClient(auth, LLMSettings(), transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(RequestError, match="API Key") as failure:
            client.complete(prompt)
    assert auth.api_key.get_secret_value() not in str(failure.value)


def test_malformed_tool_arguments_are_preserved_without_leaking_diagnostics():
    message = AssistantMessage(tool_calls=[{"id": "1", "function": {"name": "f", "arguments": "raw invalid input"}}])
    function = message.tool_calls[0].function
    assert function.arguments == "raw invalid input"
    with pytest.raises(ProtocolError) as failure:
        function.parse_arguments()
    assert function.arguments not in str(failure.value)

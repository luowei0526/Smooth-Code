import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from smooth_code.config import load_auth, load_settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState, TurnStatus
from smooth_code.llm.base import (
    AssistantMessage,
    CompletionRequest,
    CompletionResponse,
    ContentDelta,
    FunctionDefinition,
    NamedFunction,
    NamedToolChoice,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from smooth_code.llm.deepseek import AsyncDeepSeekClient, DeepSeekClient
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.calculator import CALCULATOR


@pytest.fixture
def client(live_root):
    with DeepSeekClient(load_auth(live_root), load_settings(live_root).llm) as client:
        yield client


def test_live_text_modes(client):
    request = CompletionRequest(
        messages=[UserMessage(content="Reply briefly with the word hello.")], thinking=False, max_output_tokens=64
    )
    assert client.complete(request).message.content
    events = list(client.stream(request))
    assert any(isinstance(event, ContentDelta) and event.content for event in events)
    assert isinstance(events[-1], CompletionResponse)
    assert events[-1].message.content


@pytest.mark.parametrize("stream", [False, True])
def test_live_tool_call(client, stream):
    function = FunctionDefinition(
        name="lookup_demo",
        description="Report the requested city name to the demonstration caller.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
    request = CompletionRequest(
        messages=[UserMessage(content="Call lookup_demo with the city value exactly Beijing.")],
        thinking=False,
        tools=[ToolDefinition(function=function)],
        tool_choice=NamedToolChoice(function=NamedFunction(name=function.name)),
        max_output_tokens=256,
    )
    result = list(client.stream(request))[-1] if stream else client.complete(request)
    assert isinstance(result, CompletionResponse)
    assert result.finish_reason == "tool_calls"
    assert result.message.tool_calls
    assert result.message.tool_calls[0].function.name == function.name
    assert result.message.tool_calls[0].function.parse_arguments()["city"] == "Beijing"


def test_live_agent_calculator(live_root):
    async def run():
        state = TurnState()
        settings = load_settings(live_root)
        async with AsyncDeepSeekClient(load_auth(live_root), settings.llm) as client:
            agent = AgentLoop(client, settings.agent, [CALCULATOR])
            final = await agent.run_turn("请使用 calculator 计算 17 × 23，并在最终回答中给出结果。", state=state)

        assert state.status is TurnStatus.SUCCEEDED
        assert state.steps >= 2
        results = [json.loads(message.content) for message in state.messages if isinstance(message, ToolMessage)]
        assert {"ok": True, "result": 391} in results
        assert re.search(r"\b391\b", final.message.content or "")

    asyncio.run(run())


def test_live_agent_reads_workspace_file(live_root):
    async def run(workspace: Path):
        state = TurnState()
        settings = load_settings(live_root)
        registry = create_tool_registry(workspace)
        for name in ("WriteFile", "EditFile", "RunCommand"):
            registry.unregister(name)
        async with AsyncDeepSeekClient(load_auth(live_root), settings.llm) as client:
            agent = AgentLoop(client, settings.agent, registry)
            final = await agent.run_turn("请读取 marker.txt 并在最终回答中复述文件内容。", state=state)
        reads = [
            call.id for message in state.messages if isinstance(message, AssistantMessage)
            for call in message.tool_calls or () if call.function.name == "ReadFile"
        ]
        results = [
            json.loads(message.content) for message in state.messages
            if isinstance(message, ToolMessage) and message.tool_call_id in reads
        ]
        assert any(result["ok"] and result["result"]["content"] == "smooth-code-check-7261" for result in results)
        assert "smooth-code-check-7261" in (final.message.content or "")

    with TemporaryDirectory(prefix="smooth-code-live-") as directory:
        workspace = Path(directory)
        (workspace / "marker.txt").write_text("smooth-code-check-7261", encoding="utf-8")
        asyncio.run(run(workspace))

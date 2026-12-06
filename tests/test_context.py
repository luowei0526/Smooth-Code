import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from tokenizers import Tokenizer, models
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import ContextSettings, LLMSettings, MemorySettings, Settings
from smooth_code.llm.base import (
    AssistantMessage, CompletionRequest, CompletionResponse, FunctionCall, FunctionDefinition, SystemMessage,
    ToolCall, ToolDefinition, ToolMessage, UserMessage,
)
from smooth_code.llm.deepseek import DeepSeekClient
from smooth_code.llm.tokens import TokenCounter
from smooth_code.security.models import PermissionMode
from smooth_code.sessions import storage
from smooth_code.sessions.manager import SessionManager


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix="smooth-code-context-tests-") as directory:
        yield Path(directory)


def _summary(current="继续原任务", *, previous=None):
    return {
        "用户目标": "实现项目功能", "关键技术概念": ["结构化摘要"], "文件与代码": [], "错误与修复": [],
        "问题解决过程": ["已经完成旧任务"] if previous is None else previous["问题解决过程"],
        "用户消息": [], "待办任务": ["仍有效的待办"] if previous is None else [],
        "当前工作": current, "下一步": [], "关键决策与约束": ["保留用户约束"], "工具调用摘要": [],
    }


def _response(message, finish_reason="stop"):
    return httpx.Response(200, json={
        "id": "complete", "model": "deepseek-flash",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
    })


def _assistant(content=None, *, calls=None):
    return CompletionResponse(
        id="complete", model="deepseek-flash", message=AssistantMessage(content=content, tool_calls=calls),
        finish_reason="tool_calls" if calls else "stop",
    )


def _seed(manager, identifier, auth, *, count=6):
    first = "原始指令🙂\n" + "old unique text " * 1800
    second = "第二次的原文\n" + "more history " * 1750
    with manager.open(identifier, secret=auth.api_key.get_secret_value(), writable=True) as journal:
        for index in range(1, count + 1):
            text = {1: first, 2: second}.get(index, f"user-{index}")
            journal.begin(UserMessage(content=text), PermissionMode.DEFAULT,
                          SystemMessage(content="原始系统提示") if index == 1 else None)
            if index in (1, 6):
                ids = [f"old_{index}_a", f"old_{index}_b"]
                calls = [ToolCall(id=tool_id, function=FunctionCall(name="calculator", arguments="{}"))
                         for tool_id in ids]
                journal.step = 1
                journal.response(_assistant(calls=calls), context=True)
                for tool_id in ids:
                    journal.result(ToolMessage(tool_call_id=tool_id, content='{"ok":true}'))
            journal.step += 1
            journal.response(_assistant(f"answer-{index}"), context=True)
            journal.status("succeeded")
    return first, second


def _cli(monkeypatch, workspace, auth, provider, *, window=100_000, threshold=18_000):
    monkeypatch.chdir(workspace)
    settings = Settings(llm=LLMSettings(context_window=window, max_output_tokens=512, max_retries=0),
                        context=ContextSettings(compress_threshold_tokens=threshold),
                        memory=MemorySettings(enabled=False))
    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    client = cli.AsyncDeepSeekClient
    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: client(
        auth, settings, transport=httpx.MockTransport(provider), **kwargs,
    ))


def _run(identifier, prompt="继续当前任务"):
    command = ["agent", prompt, "--session", identifier] if prompt is not None else ["session", "resume", identifier]
    return CliRunner().invoke(cli.app, [*command, "--no-mcp", "--no-stream"])


def test_context_compacts_whole_turns_merges_and_reads_archive(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    directory = manager.root / identifier
    first, second = _seed(manager, identifier, auth)
    original = (directory / "transcript.jsonl").read_bytes()
    summaries, main = [], []

    def respond(request):
        data = json.loads(request.content)
        if data.get("response_format") == {"type": "json_object"}:
            assert data["stream"] is False and data["thinking"] == {"type": "disabled"} and "tools" not in data
            source = json.loads(data["messages"][1]["content"])
            summaries.append(source)
            history = source["新增历史"]
            assert history[0]["content"] == (first if len(summaries) == 1 else second)
            if len(summaries) == 1:
                assert [row["role"] for row in history] == ["user", "assistant", "tool", "tool", "assistant"]
                assert {r["tool_call_id"] for r in history if r["role"] == "tool"} == {"old_1_a", "old_1_b"}
            return _response({"content": json.dumps(_summary(
                "仍在执行" if len(summaries) == 1 else "根据用户纠正更新工作",
                previous=source["已有摘要"],
            ), ensure_ascii=False)})
        main.append(data)
        messages = data["messages"]
        assert messages[0]["content"].startswith("原始系统提示\n")
        assert "ReadArchivedMessage" in {tool["function"]["name"] for tool in data["tools"]}
        retained_calls = [row["tool_call_id"] for row in messages if row["role"] == "tool"]
        assert set(retained_calls) >= {"old_6_a", "old_6_b"}
        if len(main) == 1:
            assert [row["content"] for row in messages if row["role"] == "user"] == [
                second, "user-3", "user-4", "user-5", "user-6", "继续当前任务",
            ]
            calls = [
                {"id": call_id, "type": "function", "function": {
                    "name": "ReadArchivedMessage",
                    "arguments": json.dumps({"message_id": msg_id, "offset": 1, "length": 3}),
                }}
                for call_id, msg_id in [("archive", "message_2"), ("scope", "message_1"), ("recent", "message_7")]
            ]
            return _response({"tool_calls": calls}, "tool_calls")
        if len(main) == 2:
            expected = {row["tool_call_id"]: json.loads(row["content"]) for row in messages[-3:]}
            assert expected["archive"]["result"]["content"] == first[1:4]
            assert expected["archive"]["result"]["next_offset"] == 4
            assert expected["scope"]["error"] == expected["recent"]["error"] == "not_found"
        else:
            assert [row["content"] for row in messages if row["role"] == "user"] == [
                "user-3", "user-4", "user-5", "user-6", "继续当前任务", "用户补充纠正",
            ]
        return _response({"content": "运行完成"})

    _cli(monkeypatch, workspace, auth, respond)
    first_run = _run(identifier)
    assert first_run.exit_code == 0, first_run.exception
    committed = storage.read_json(directory / "summary.json")
    assert committed["covered_through_seq"] == 6
    before = storage.read_json(directory / committed["snapshots"]["before"])
    after = storage.read_json(directory / committed["snapshots"]["after"])
    assert first in [row["content"] for row in before["request"]["messages"] if row["role"] == "user"]
    assert after["request"] == main[0]
    assert after["estimate"]["tokens"] < before["estimate"]["tokens"]
    assert summaries[0]["已有摘要"] is None
    second_run = _run(identifier, "用户补充纠正")
    assert second_run.exit_code == 0, (second_run.exception, second_run.stderr)
    assert summaries[1]["已有摘要"]["待办任务"] == ["仍有效的待办"]
    latest = storage.read_json(directory / "summary.json")
    assert latest["summary"]["当前工作"] == "根据用户纠正更新工作"
    assert latest["summary"]["问题解决过程"] == ["已经完成旧任务"]
    assert latest["summary"]["待办任务"] == []
    assert latest["summary"]["用户消息"] == [
        {"message_id": f"message_{seq}", "archive_ref": f"transcript.jsonl#{seq}"} for seq in (2, 7)
    ]
    assert (directory / "transcript.jsonl").read_bytes().startswith(original)
    events = list(storage.read_lines(directory / "events.jsonl"))
    audit = [event for event in events if event["kind"] in {"context_summary_request", "request"}]
    assert [event["kind"] for event in audit] == [
        "context_summary_request", "request", "request", "context_summary_request", "request",
    ]
    assert all(event["input_tokens"] > 0 and event["token_count_method"] == "utf8_bytes" for event in audit)


@pytest.mark.parametrize("window", [100_000, 40_000, None])
def test_context_repairs_bounded_and_falls_back_only_with_known_space(workspace, auth, monkeypatch, window):
    if window is None:
        auth = auth.model_copy(update={"model": "unlisted-model"})
    manager = SessionManager(workspace)
    identifier = manager.create()
    first, _ = _seed(manager, identifier, auth)
    calls = []

    def respond(request):
        data = json.loads(request.content)
        calls.append(data)
        if "response_format" in data:
            return _response({"content": '{"用户目标":7}'})
        assert any(row.get("content") == first for row in data["messages"])
        return _response({"content": "fallback"})

    _cli(monkeypatch, workspace, auth, respond, window=window)
    result = _run(identifier)
    assert len([data for data in calls if "response_format" in data]) == 3
    assert sum("重新生成" in data["messages"][0]["content"] for data in calls if "response_format" in data) == 2
    assert (result.exit_code == 0) is (window == 100_000)
    if window is None:
        assert "模型窗口未知" in result.stderr
    elif window == 40_000:
        assert "超过模型输入预算" in result.stderr
    assert storage.read_json(manager.root / identifier / "summary.json") == {"version": 1, "summary": None}


def test_context_recovers_after_both_snapshots_but_before_commit(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    _seed(manager, identifier, auth)
    directory = manager.root / identifier
    observed = []

    def respond(request):
        data = json.loads(request.content)
        observed.append(data)
        if "response_format" in data:
            return _response({"content": json.dumps(_summary(), ensure_ascii=False)})
        return _response({"content": "resumed"})

    _cli(monkeypatch, workspace, auth, respond)
    original_write = storage.atomic_bytes

    def interrupted(path, payload, **options):
        if path.name == "summary.json":
            raise OSError("interrupted before commit")
        original_write(path, payload, **options)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_bytes", interrupted)
        failed = _run(identifier)
    assert failed.exit_code == 1 and "无法提交上下文摘要" in failed.stderr
    assert ["response_format" in data for data in observed] == [True]
    assert len(list(directory.glob("context_*.json"))) == 2
    assert storage.read_json(directory / "summary.json")["summary"] is None
    resumed = _run(identifier, None)
    assert resumed.exit_code == 0, resumed.exception
    assert json.loads(observed[1]["messages"][1]["content"])["已有摘要"] is None
    assert "response_format" not in observed[2]


def test_model_budget_triggers_compression_earlier_than_configured_threshold(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    _seed(manager, identifier, auth)
    seen = []

    def respond(request):
        payload = json.loads(request.content)
        seen.append(payload)
        if "response_format" in payload:
            content = "{}" if len(seen) == 1 else json.dumps(_summary(), ensure_ascii=False)
            return _response({"content": content})
        return _response({"content": "finished"})

    _cli(monkeypatch, workspace, auth, respond, window=45_000, threshold=350_000)
    result = _run(identifier)
    assert result.exit_code == 0, (result.exception, result.stderr)
    assert ["response_format" in payload for payload in seen] == [True, True, False]
    directory = manager.root / identifier
    committed = storage.read_json(directory / "summary.json")
    before = storage.read_json(directory / committed["snapshots"]["before"])
    after = storage.read_json(directory / committed["snapshots"]["after"])
    assert after["estimate"]["tokens"] < after["input_budget"] < before["estimate"]["tokens"] < 350_000


def test_protected_turn_over_budget_pauses_before_network(workspace, auth, monkeypatch):
    manager = SessionManager(workspace)
    identifier = manager.create()
    seen = []

    def respond(request):
        seen.append(request)
        return _response({"content": "unexpected"})

    _cli(monkeypatch, workspace, auth, respond, window=15_000)
    prompt = "正在执行的工作" * 1400
    result = _run(identifier, prompt)
    assert result.exit_code == 1 and "超过模型输入预算" in result.stderr
    assert seen == []
    with manager.open(identifier) as journal:
        assert journal.incomplete and journal.messages == [UserMessage(content=prompt)]


def test_context_resumes_pending_tool_batch_before_compression(workspace, auth, monkeypatch):
    (workspace / "AGENTS.md").write_text("恢复时的项目规则", encoding="utf-8")
    manager = SessionManager(workspace)
    identifier = manager.create()
    _seed(manager, identifier, auth)
    raw = json.dumps({"ok": True, "result": "x" * 51_000})
    with manager.open(identifier, writable=True) as journal:
        journal.begin(UserMessage(content="本轮仍有工具未完成"), PermissionMode.DEFAULT, None)
        journal.step = 1
        arguments = json.dumps({"operation": "add", "a": 1, "b": 2})
        journal.response(_assistant(calls=[
            ToolCall(id=key, function=FunctionCall(name="calculator", arguments=arguments))
            for key in ("already-done", "pending-calculator")
        ]), context=True)
        journal.result(ToolMessage(tool_call_id="already-done", content=raw))

    def respond(request):
        payload = json.loads(request.content)
        if "response_format" in payload:
            # The recovered active tool transaction must stay outside the summary.
            assert "pending-calculator" not in payload["messages"][1]["content"]
            assert "恢复时的项目规则" not in payload["messages"][0]["content"]
            return _response({"content": json.dumps(_summary(), ensure_ascii=False)})
        assert payload["messages"][0]["content"].startswith(
            "恢复时的项目规则\n\n原始系统提示\n\n以下 JSON 是当前会话的历史摘要"
        )
        calling, done, recovered = payload["messages"][-3:]
        assert [call["id"] for call in calling["tool_calls"]] == ["already-done", "pending-calculator"]
        assert done["tool_call_id"] == "already-done" and len(done["content"]) < 4000
        assert recovered["tool_call_id"] == "pending-calculator" and json.loads(recovered["content"])["ok"]
        return _response({"content": "recovered"})

    _cli(monkeypatch, workspace, auth, respond)
    result = _run(identifier, None)
    assert result.exit_code == 0, (result.exception, result.stderr)
    with manager.open(identifier) as journal:
        assert not journal.incomplete
        assert any(isinstance(row.message, ToolMessage) and row.message.content == raw for row in journal.records)


def test_request_counts_tool_schema_and_respects_model_configuration(workspace, auth):
    path = workspace / "tokenizer.json"
    Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "hello": 1}, unk_token="[UNK]")).save(str(path))
    assert TokenCounter(path).count(b"hello").method == "local_tokenizer"
    path.write_text("broken", encoding="utf-8")
    assert TokenCounter(path).count("测试".encode()).tokens == 38
    official = auth.model_copy(update={"base_url": type(auth.base_url)("https://api.deepseek.com"),
                                       "model": "deepseek-flash"})
    request = CompletionRequest(messages=[UserMessage(content="test")], thinking=False)
    with DeepSeekClient(official, LLMSettings()) as client:
        assert client.measure(request).input_budget == 1_000_000 - 8192
        tool_request = request.model_copy(update={"tools": [
            ToolDefinition(function=FunctionDefinition(
                name="lookup", parameters={"type": "object", "description": "long tool schema " * 10},
            )),
        ]})
        assert client.measure(tool_request, stream=True).estimate.tokens > client.measure(request).estimate.tokens + 100
    with DeepSeekClient(official, LLMSettings(context_window=5000, max_output_tokens=500)) as client:
        assert client.measure(request).input_budget == 4500
    with DeepSeekClient(official.model_copy(update={"model": "custom"}), LLMSettings()) as client:
        assert client.measure(request).input_budget is None

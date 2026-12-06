import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli
from smooth_code.config import load_agent_instructions
from smooth_code.llm.deepseek import DeepSeekClient

runner = CliRunner()


@pytest.fixture
def project_dir(monkeypatch):
    with TemporaryDirectory(prefix="smooth-code-test-") as directory, monkeypatch.context() as patch:
        path = Path(directory)
        patch.chdir(path)
        yield path


def test_help_and_missing_auth(project_dir):
    assert runner.invoke(cli.app, ["--help"]).exit_code == 0
    result = runner.invoke(cli.app, ["chat", "hello"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "缺少 auth.json" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_and_blank_agent_instructions(project_dir):
    assert load_agent_instructions(project_dir) == ""
    (project_dir / "AGENTS.md").write_text(" \n\t", encoding="utf-8-sig")
    assert load_agent_instructions(project_dir) == ""


@pytest.mark.parametrize("file_kind", ["directory", "invalid_utf8"])
def test_unreadable_agent_instructions_stop_turn(project_dir, file_kind):
    path = project_dir / "AGENTS.md"
    if file_kind == "directory":
        path.mkdir()
    else:
        path.write_bytes(b"\xff")
    result = runner.invoke(cli.app, ["agent", "hello", "--no-mcp"])
    assert result.exit_code == 1
    assert "AGENTS.md" in result.stderr and "UTF-8" in result.stderr
    assert not (project_dir / "data" / "sessions").exists()


def test_invalid_auth_does_not_print_secret(project_dir, auth):
    key = auth.api_key.get_secret_value()
    (project_dir / "auth.json").write_text(f'{{"api_key":"{key}",', encoding="utf-8")
    result = runner.invoke(cli.app, ["chat", "hello"])
    assert result.exit_code == 1
    assert key not in result.output
    assert "无法加载 auth.json" in result.stderr


def test_invalid_token_limits_are_reported_as_config_error(project_dir):
    (project_dir / "config.toml").write_text(
        "[llm]\ncontext_window = 64\nmax_output_tokens = 64\n", encoding="utf-8"
    )
    result = runner.invoke(cli.app, ["chat", "hello"])
    assert result.exit_code == 1
    assert "config.toml 配置无效" in result.stderr


def test_chat_output_modes_and_api_failure(monkeypatch, project_dir, auth):
    key = auth.api_key.get_secret_value()
    values = auth.model_dump(mode="json") | {"api_key": key}
    (project_dir / "auth.json").write_text(json.dumps(values), encoding="utf-8-sig")
    (project_dir / "config.toml").write_text("[llm]\nmax_output_tokens = 32\n", encoding="utf-8")
    replies = iter([
        httpx.Response(200, json={"id": "x", "model": auth.model, "choices": [{
            "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[hello]"},
        }]}),
        httpx.Response(200, content=(
            'data: {"id":"x","model":"deepseek-flash","choices":[{"index":0,'
            '"delta":{"reasoning_content":"private reasoning","content":"hello"}}]}\n\n'
            'data: {"id":"x","model":"deepseek-flash","choices":[{"index":0,'
            '"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        ).encode()),
        httpx.Response(401, text=key),
    ])
    payloads = []

    def handle(request):
        payloads.append(json.loads(request.content))
        return next(replies)

    monkeypatch.setattr(cli, "DeepSeekClient", lambda auth, settings, **kwargs: DeepSeekClient(
        auth, settings, transport=httpx.MockTransport(handle), **kwargs,
    ))
    text = runner.invoke(cli.app, ["chat", "hi", "--no-stream", "--system", "test"])
    assert (text.exit_code, text.stdout, text.stderr) == (0, "[hello]\n", "")
    stream = runner.invoke(cli.app, ["chat", "hi"])
    assert (stream.exit_code, stream.stdout, stream.stderr) == (0, "hello\n", "")
    assert payloads[0]["messages"][0] == {"role": "system", "content": "test"}
    assert payloads[0]["max_tokens"] == 32
    failure = runner.invoke(cli.app, ["chat", "hi"])
    assert failure.exit_code == 1
    assert failure.stdout == ""
    assert "HTTP 401" in failure.stderr
    assert key not in failure.output


def test_ctrl_c_returns_130(monkeypatch):
    def interrupt(_root):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "load_auth", interrupt)
    result = runner.invoke(cli.app, ["chat", "hello"])
    assert result.exit_code == 130
    assert "已中断" in result.stderr

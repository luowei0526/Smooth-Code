import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from typer.testing import CliRunner

from smooth_code import cli, skills
from smooth_code.config import MemorySettings, Settings
from smooth_code.llm.base import FunctionCall, ToolCall
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.registry import ToolRegistry


@pytest.fixture
def skill_directory():
    with TemporaryDirectory(prefix="smooth-code-skill-tests-") as directory:
        yield Path(directory)


def _skill(root, folder, name, body="完整技能正文"):
    directory = root / folder
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: >\n  技能简介\n  与使用场景\n---\n\n{body}\n",
        encoding="utf-8-sig",
    )
    return directory


def test_skill_catalog_rejects_invalid_and_duplicate_manifests(skill_directory, caplog):
    root = skill_directory / "skills"
    missing = skills.SkillCatalog(root)
    assert missing.prompt() == "" and missing.tools() == ()
    root.mkdir()
    assert skills.SkillCatalog(root).prompt() == ""
    _skill(root, "versioned-2.0", "valid")
    for version in (1, 2, 3):
        _skill(root, f"duplicate-{version}", "duplicate")
    invalid = _skill(root, "broken", "broken")
    (invalid / "SKILL.md").write_text("---\nname: [\n---\n", encoding="utf-8")
    catalog = skills.SkillCatalog(root)
    assert json.loads(catalog.prompt().splitlines()[-1]) == [
        {"name": "valid", "description": "技能简介 与使用场景"},
    ]
    assert "broken/SKILL.md" in caplog.text and "duplicate" in caplog.text
    _skill(root, "added", "added")
    assert '"name":"added"' not in catalog.prompt()
    assert '"name":"added"' in skills.SkillCatalog(root).prompt()


def test_skill_tools_only_read_relative_text_inside_the_named_skill(skill_directory):
    folder = _skill(skill_directory, "skill-versioned", "example")
    reference = folder / "notes.md"
    reference.write_text("参考内容", encoding="utf-8")
    (folder / "binary").write_bytes(b"\xff")
    outside = skill_directory / "outside.md"
    outside.write_text("外部文件", encoding="utf-8")
    (folder / "linked.md").hardlink_to(outside)
    registry = ToolRegistry(skills.SkillCatalog(skill_directory).tools())

    async def call(tool, **args):
        response = await registry.dispatch(ToolCall(
            id="request", function=FunctionCall(name=tool, arguments=json.dumps(args)),
        ))
        return json.loads(response.content)

    async def run():
        unknown = await call("LoadSkill", name="missing")
        assert unknown == {"ok": False, "error": "unknown_skill", "result": {"available": ["example"]}}
        load = await call("LoadSkill", name="example")
        assert load["result"]["content"].endswith("完整技能正文\n")
        read = await call("ReadSkillResource", name="example", relative_path="notes.md")
        assert read["result"]["content"] == "参考内容"
        for path in ("../outside.md", "..\\outside.md", str(outside), "C:\\outside.md"):
            assert (await call("ReadSkillResource", name="example", relative_path=path))["error"] == "invalid_path"
        assert (await call("ReadSkillResource", name="example", relative_path="linked.md"))["error"] == "path_link_blocked"
        assert (await call("ReadSkillResource", name="example", relative_path="binary"))["error"] == "invalid_encoding"

    asyncio.run(run())


def test_agent_advertises_skills_and_loads_instructions_and_references_on_demand(
    skill_directory, agent_project, auth, monkeypatch,
):
    root = skill_directory / "installed" / "skills"
    folder = _skill(root, "example-2.0.0", "example")
    (folder / "notes.md").write_text("附带资料正文", encoding="utf-8")
    (agent_project / "AGENTS.md").write_text("项目规则", encoding="utf-8")
    workspace = skill_directory / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(skills, "_ROOT", root)
    monkeypatch.setattr(cli, "load_auth", lambda _: auth)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(memory=MemorySettings(enabled=False)))
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        system = payload["messages"][0]
        assert system["role"] == "system"
        assert system["content"].startswith("项目规则\n\n附加规则\n\n可用技能目录")
        assert "技能简介 与使用场景" in system["content"]
        assert {"LoadSkill", "ReadSkillResource"} <= {tool["function"]["name"] for tool in payload["tools"]}
        if len(requests) == 1:
            assert "完整技能正文" not in request.content.decode()
            assert "附带资料正文" not in request.content.decode()
            tool = "LoadSkill"
            args = {"name": "example"}
        elif len(requests) == 2:
            result = json.loads(payload["messages"][-1]["content"])
            assert result["result"]["content"].endswith("完整技能正文\n")
            assert "附带资料正文" not in request.content.decode()
            tool = "ReadSkillResource"
            args = {"name": "example", "relative_path": "notes.md"}
        else:
            assert json.loads(payload["messages"][-1]["content"])["result"]["content"] == "附带资料正文"
            return completion({"content": "完成"}, "stop")
        return completion({"tool_calls": [{
            "id": tool, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)},
        }]}, "tool_calls")

    def completion(message, finish):
        return httpx.Response(200, json={"id": "reply", "model": "deepseek-flash", "choices": [{
            "index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish,
        }]})

    monkeypatch.setattr(cli, "AsyncDeepSeekClient", lambda auth, settings, **kwargs: AsyncDeepSeekClient(
        auth, settings, transport=httpx.MockTransport(respond), **kwargs,
    ))
    manager = SessionManager(workspace, storage_project=agent_project)
    identifier = manager.create()
    result = CliRunner().invoke(cli.app, [
        "agent", "用 example 技能", "--system", "附加规则", "--workspace", str(workspace),
        "--session", identifier, "--no-stream", "--no-mcp",
    ])
    assert result.exit_code == 0, (result.exception, result.stderr)
    assert result.stdout == "完成\n" and len(requests) == 3
    session = manager.root / identifier
    snapshot = json.loads((session / "requests" / "request_000002.json").read_bytes())
    assert snapshot == requests[1]
    transcript = (session / "transcript.jsonl").read_text(encoding="utf-8")
    assert "可用技能目录" not in transcript and "附带资料正文" in transcript

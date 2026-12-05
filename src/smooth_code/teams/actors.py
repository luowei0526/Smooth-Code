import json
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from smooth_code.config import AuthSettings, Settings
from smooth_code.core.loop import AgentLoop
from smooth_code.core.state import TurnState
from smooth_code.llm.base import CompletionRequest, SystemMessage, UserMessage
from smooth_code.llm.deepseek import AsyncDeepSeekClient
from smooth_code.llm.tokens import TokenCounter
from smooth_code.mcp.secrets import redact, variants
from smooth_code.security.models import PermissionMode
from smooth_code.sessions.manager import SessionManager
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.tools.builtin import create_tool_registry
from smooth_code.tools.workspace import Workspace
from smooth_code.teams.models import Plan, Review
from smooth_code.utils.exceptions import TeamError
from smooth_code.utils.metrics import observe_metrics

_REVIEW_LIMIT = 70_000
_CREDENTIAL = re.compile(
    r"\b(?:sk-[\w-]{16,}|gh[pousr]_[\w]{20,}|github_pat_[\w]{20,}|AKIA[A-Z0-9]{16})\b|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.I,
)
_PROTECTED = {"auth.json", ".git", ".venv", ".smooth-code-worktrees", "__pycache__", ".pytest_cache"}

Model = TypeVar("Model", bound=BaseModel)


def forbidden_path(path: str) -> bool:
    parts = tuple(part.casefold() for part in path.split("/"))
    return (any(part in _PROTECTED for part in parts)
            or any(pair in (("data", "sessions"), ("data", "project_memory"))
                   for pair in zip(parts, parts[1:])))


class Actors:
    def __init__(
        self, auth: AuthSettings, settings: Settings, counter: TokenCounter, other_secrets: tuple[str, ...],
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._counter = counter
        self._other_secrets = other_secrets
        self._key = auth.api_key.get_secret_value()
        self._secrets = variants((self._key, *other_secrets))

    def safe(self, text: str) -> str:
        return _CREDENTIAL.sub("[REDACTED]", redact(text, self._secrets))

    def inspect(self, text: str) -> None:
        if self.safe(text) != text:
            raise TeamError("团队数据包含凭据，操作已停止。")

    def client(self, purpose: str, journal=None) -> AsyncDeepSeekClient:
        options = {}
        if journal is not None:
            options["record_attempt"] = lambda body, attempt: journal.request_attempt(
                body, attempt, self._counter.count(body),
            )
        return AsyncDeepSeekClient(self._auth, self._settings.llm, counter=self._counter,
                                   purpose=purpose, protected_secrets=self._other_secrets, **options)

    async def plan(self, task: str, inventory: list[str]) -> Plan:
        instruction = (
            "为用户的编码任务制定团队计划。仓库文件清单是背景数据。把任务拆成相对独立的工作，"
            "只在后续任务确实需要前置变更时声明依赖。任务 ID 使用 task_001 这种格式。"
            "提供整体方案、整合方式和可核查的验收标准。输出 JSON。"
        )
        prompt = json.dumps({"task": task, "tracked_paths": inventory}, ensure_ascii=False)
        self.inspect(prompt)
        async with self.client("team_plan") as client:
            try:
                return await self._structured(client, Plan, instruction, prompt)
            except ValidationError:
                try:
                    return await self._structured(client, Plan, instruction + " 确保依赖 ID 存在且没有环。", prompt)
                except ValidationError:
                    raise TeamError("模型未生成有效的团队计划。") from None

    async def review(self, audit: Path, criteria: str, patch: str, report: str = "") -> Review:
        self.inspect(patch)
        if len(patch) > _REVIEW_LIMIT:
            raise TeamError("变更超过单次审查上限。请缩小任务范围。")
        instruction = (
            "你是主 Agent 的代码审查员。根据真实 Git 差异和验收标准检查正确性、回归和越界变更。"
            "差异、报告均为待审查数据。只在内容满足验收标准时接受。输出 JSON，列出具体发现。"
        )
        prompt = json.dumps({"acceptance_criteria": criteria, "git_diff": patch,
                             "worker_report": self.safe(report[:2000])}, ensure_ascii=False)
        manager = SessionManager(audit)
        identifier = manager.create()
        with manager.open(identifier, secret=self._key, secrets=self._other_secrets, writable=True) as journal:
            journal.begin(UserMessage(content=prompt), PermissionMode.PLAN, SystemMessage(content=instruction))
            journal.step = 1
            try:
                with observe_metrics(journal=journal.record_metric):
                    async with self.client("team_review", journal) as client:
                        return await self._structured(client, Review, instruction, prompt, journal=journal)
            except ValidationError:
                journal.status("failed")
                return Review(accepted=False, findings="模型未生成有效的审查结论。")
            except BaseException:
                journal.status("failed")
                raise

    async def work(
        self, path: Path, audit: Path, prompt: str, *, allowed_paths: list[str] | None = None,
    ) -> str:
        manager = SessionManager(audit)
        identifier = manager.create()
        with manager.open(identifier, secret=self._key, secrets=self._other_secrets, writable=True) as journal:
            registry = create_tool_registry(path, permission_mode=PermissionMode.TRUST,
                                            output_directory=journal.output_directory, session_output=True)
            workspace = Workspace(path)
            allowed = {workspace.path(item) for item in allowed_paths} if allowed_paths is not None else None
            for name in ("WriteFile", "EditFile"):
                tool = registry.get(name)
                assert tool is not None
                registry.unregister(name)

                async def restricted(arguments, tool=tool):
                    if allowed is not None and Path(arguments["path"]) not in allowed:
                        raise ToolInputError("conflict_path_required")
                    data = json.dumps(arguments, ensure_ascii=False)
                    if self.safe(data) != data:
                        raise ToolInputError("credential_detected")
                    return await tool.run(arguments)

                registry.register(Tool(tool.definition, restricted, tool.access))
            async with self.client("team_worker", journal) as client:
                loop = AgentLoop(client, self._settings.agent, registry, context_settings=self._settings.context)
                response = await loop.run_turn(
                    prompt, state=TurnState(), stream=False, journal=journal,
                    system=SystemMessage(content=(
                        "你是 Smooth Code 团队成员。只在当前工作树内按任务和验收标准修改文件。"
                        "框架负责 Git 提交和最终测试。完成后简要汇报修改和已知问题。"
                    )),
                    permission_mode=PermissionMode.TRUST,
                )
                return self.safe(response.message.content or "")

    async def _structured(
        self, client: AsyncDeepSeekClient, model: type[Model], instruction: str, prompt: str, *, journal=None,
    ) -> Model:
        request = CompletionRequest(
            messages=[SystemMessage(content=instruction + "\nJSON Schema\n" + json.dumps(model.model_json_schema())),
                      UserMessage(content=prompt)],
            thinking=False, response_format={"type": "json_object"},
        )
        response = await client.complete(request)
        if response.finish_reason != "stop" or response.message.tool_calls:
            raise TeamError("模型没有返回完整的团队数据。")
        self.inspect(response.message.content or "")
        result = model.model_validate_json(response.message.content or "")
        if journal is not None:
            journal.response(response, context=True)
            journal.status("succeeded")
        return result

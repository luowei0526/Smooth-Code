import hashlib
import json
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from smooth_code.llm.base import AssistantMessage, CompletionResponse, Message, SystemMessage, ToolCall, ToolMessage, UserMessage
from smooth_code.llm.tokens import TokenEstimate
from smooth_code.mcp.secrets import redact, variants
from smooth_code.mcp.versions import ToolVersion
from smooth_code.security.command_guard import is_version_probe
from smooth_code.security.models import Operation, PermissionMode, ToolAccess
from smooth_code.sessions import storage
from smooth_code.tools.base import ToolInputError
from smooth_code.utils.exceptions import SessionError
from smooth_code.utils.metrics import Metric

logger = logging.getLogger(__name__)


class Record(BaseModel):
    seq: int
    turn: int
    step: int
    message: Message
    finish_reason: str | None = None
    context: bool = True
    permission_mode: PermissionMode | None = None
    skipped: str | None = None
    mcp_tools: dict[str, str] | None = None
    team_event: str | None = None


type RequestKind = Literal["request", "summary_request", "context_summary_request", "memory_update_request"]


class Event(BaseModel):
    kind: RequestKind | Literal["tool_started", "run_status", "recovery", "context", "metric"]
    turn: int
    step: int
    call_id: str | None = None
    replay_safe: bool = False
    fingerprint: str | None = None
    status: str | None = None
    file: str | None = None
    attempt: int | None = None
    input_tokens: int | None = None
    token_count_method: str | None = None
    metric: Metric | None = None


def now() -> str:
    return datetime.now(UTC).isoformat()


def _estimate_fields(estimate: TokenEstimate | None) -> dict:
    if estimate is None:
        return {}
    return {"input_tokens": estimate.tokens, "token_count_method": estimate.method}


class SessionJournal:
    def __init__(self, directory: Path, metadata: dict, *, secret: str = "", secrets: tuple[str, ...] = (),
                 repair: bool = False) -> None:
        self.directory = directory
        self.metadata = metadata
        self.id: str = metadata["id"]
        self.output_directory = storage.checked(directory / "tool_outputs", directory=True)
        self._request_directory = storage.checked(directory / "requests", directory=True)
        self._transcript = directory / "transcript.jsonl"
        self._events = directory / "events.jsonl"
        self._secrets = variants((secret, *secrets))
        try:
            self.records = [Record.model_validate(row) for row in storage.read_lines(self._transcript, repair=repair)]
            self.events = [Event.model_validate(row) for row in storage.read_lines(self._events, repair=repair)]
        except ValidationError:
            raise SessionError("会话日志记录格式无效，已保留原件。") from None
        if any(index != record.seq for index, record in enumerate(self.records, 1)):
            raise SessionError("会话消息序号无效。")
        self.turn = max((row.turn for row in self.records), default=0)
        self.step = self.accepted_steps
        self._next_request = max((int(match[1]) for item in self._request_directory.iterdir()
                                  if (match := re.fullmatch(r"request_(\d+)\.json", item.name))), default=0) + 1
        if repair:
            for record in self.records:
                if isinstance(record.message, ToolMessage):
                    self._materialize(record)
            self.snapshot()

    @property
    def messages(self) -> list[Message]:
        return [row.message for row in self.context_records()]

    def context_records(self) -> list[Record]:
        rows = []
        results = []
        order: dict[str, int] = {}
        for row in self.records:
            if not row.context:
                continue
            if isinstance(row.message, ToolMessage):
                results.append(row)
                continue
            if results:
                rows.extend(sorted(results, key=lambda item: order.get(item.message.tool_call_id, len(order))))
                results.clear()
            rows.append(row)
            calls = row.message.tool_calls if isinstance(row.message, AssistantMessage) else None
            order = {call.id: index for index, call in enumerate(calls or ())}
        rows.extend(sorted(results, key=lambda item: order.get(item.message.tool_call_id, len(order))))
        return rows

    def record_metric(self, metric: Metric) -> None:
        try:
            self._event("metric", metric=metric)
        except (OSError, SessionError):
            logger.warning("Could not save session metrics.")

    @property
    def accepted_steps(self) -> int:
        return max((row.step for row in self.records if row.turn == self.turn and row.context
                    and isinstance(row.message, AssistantMessage)), default=0)

    @property
    def permission_mode(self) -> PermissionMode | None:
        return next((row.permission_mode for row in reversed(self.records)
                     if row.turn == self.turn and isinstance(row.message, UserMessage)), None)

    @property
    def incomplete(self) -> bool:
        active = [row for row in self.records if row.turn == self.turn and row.context]
        return any(isinstance(row.message, UserMessage) for row in active) and not any(
            row.finish_reason == "stop" and isinstance(row.message, AssistantMessage) for row in active
        )

    def pending(self) -> list[ToolCall]:
        if not self.incomplete:
            return []
        batch = next((row for row in reversed(self.records) if row.turn == self.turn and row.context
                      and isinstance(row.message, AssistantMessage)), None)
        if batch is None or not isinstance(batch.message, AssistantMessage):
            return []
        completed = {row.message.tool_call_id for row in self.records if row.seq > batch.seq and row.context
                     and isinstance(row.message, ToolMessage)}
        return [call for call in batch.message.tool_calls or () if call.id not in completed]

    def pending_mcp_tools(self) -> dict[str, str]:
        return next((row.mcp_tools or {} for row in reversed(self.records) if row.turn == self.turn and row.context
                     and isinstance(row.message, AssistantMessage)), {})

    def load_mcp_tools(self) -> dict[str, ToolVersion]:
        path = self.directory / "mcp_tools.json"
        if not path.exists():
            return {}
        data = storage.read_json(path)
        if not all(re.fullmatch(r"mcp_[A-Za-z0-9_-]+", key) for key in data):
            raise SessionError("会话中的 MCP 工具缓存格式无效。")
        try:
            return {key: ToolVersion.model_validate(value) for key, value in data.items()}
        except ValidationError:
            raise SessionError("会话中的 MCP 工具缓存格式无效。") from None

    def save_mcp_tools(self, loaded: dict[str, ToolVersion]) -> None:
        try:
            data = {name: version.model_dump(mode="json") for name, version in loaded.items()}
            storage.atomic_bytes(self.directory / "mcp_tools.json", storage.encode(self._clean(data)))
        except OSError:
            raise SessionError("无法保存会话的 MCP 工具缓存。") from None

    def started(self, call_id: str) -> Event | None:
        return next((event for event in reversed(self.events)
                     if event.turn == self.turn and event.kind == "tool_started" and event.call_id == call_id), None)

    def check_secret(self, data: object) -> None:
        if self._clean(data) != data:
            raise SessionError("会话内容包含已配置的 API Key，已停止处理。")

    def begin(
        self, message: UserMessage, mode: PermissionMode, system: SystemMessage | None, *, team_event: str | None = None,
    ) -> None:
        if self.incomplete:
            raise SessionError(f"上一轮尚未完成，请使用 session resume {self.id}。")
        if system is not None and self.records:
            raise SessionError("系统消息只能在会话的第一轮设置。")
        self.check_secret(message.model_dump(mode="json"))
        if system is not None:
            self.check_secret(system.model_dump(mode="json"))
        self.turn += 1
        self.step = 0
        if system is not None:
            self._record(system)
        self._record(message, permission_mode=mode, team_event=team_event)
        self.status("running")

    def status(self, status: str) -> None:
        self._event("run_status", status=status)
        self.snapshot()

    def snapshot(self) -> None:
        latest = next((event for event in reversed(self.events)
                       if event.kind == "run_status" and event.turn == self.turn), None)
        task = next((row.seq for row in reversed(self.records) if row.turn == self.turn
                     and isinstance(row.message, UserMessage)), None)
        last_request = next((event.step for event in reversed(self.events)
                             if event.turn == self.turn and event.kind == "request"), None)
        status = latest.status if latest else ("interrupted" if self.incomplete else "ready")
        if self.turn and not self.incomplete and any(row.finish_reason == "stop" and row.context
                                                    and row.turn == self.turn for row in self.records):
            status = "succeeded"
        storage.atomic_bytes(self.directory / "state.json", storage.encode({
            "id": self.id, "turn": self.turn, "model_steps": self.accepted_steps,
            "last_requested_step": last_request, "task_message_seq": task,
            "status": status, "incomplete": self.incomplete, "pending_tool_calls": [call.id for call in self.pending()],
            "permission_mode": self.permission_mode, "summary_file": "summary.json", "updated_at": now(),
        }))

    def request_attempt(self, body: bytes, attempt: int, estimate: TokenEstimate | None = None) -> None:
        self._record_request(body, attempt, kind="request", estimate=estimate)

    def summary_attempt(self, body: bytes, attempt: int, estimate: TokenEstimate | None = None) -> None:
        self._record_request(body, attempt, kind="summary_request", estimate=estimate)

    def context_summary_attempt(self, body: bytes, attempt: int, estimate: TokenEstimate) -> None:
        self._record_request(body, attempt, kind="context_summary_request", estimate=estimate)

    def memory_update_attempt(self, body: bytes, attempt: int, estimate: TokenEstimate | None = None) -> None:
        self._record_request(body, attempt, kind="memory_update_request", estimate=estimate)

    def _record_request(
        self, body: bytes, attempt: int, *, kind: RequestKind, estimate: TokenEstimate | None,
    ) -> None:
        self.check_secret(json.loads(body))
        name = f"request_{self._next_request:06d}.json"
        storage.atomic_bytes(self._request_directory / name, body, replace=False)
        self._next_request += 1
        self._event(kind, file=name, attempt=attempt, **_estimate_fields(estimate))
        self.snapshot()

    def context_event(self, status: str, estimate: TokenEstimate, *, file: str | None = None) -> None:
        self._event("context", status=status, file=file, **_estimate_fields(estimate))

    def response(self, response: CompletionResponse, *, context: bool,
                 mcp_tools: dict[str, str] | None = None) -> AssistantMessage:
        data = response.message.model_dump(mode="json")
        cleaned = self._clean(data)
        if response.message.tool_calls and cleaned != data and context:
            self._record(response.message, context=False, finish_reason=response.finish_reason)
            raise SessionError("工具调用包含已配置的 API Key，已停止执行。")
        message = self._record(response.message, context=context, finish_reason=response.finish_reason,
                               mcp_tools=mcp_tools).message
        assert isinstance(message, AssistantMessage)
        return message

    def before_tool(self, call: ToolCall, access: ToolAccess, arguments: dict) -> None:
        self.check_secret(arguments)
        normalized = arguments.copy()
        if access.path_argument is not None:
            normalized[access.path_argument] = os.path.normcase(normalized[access.path_argument])
        if access.operation is Operation.COMMAND and call.function.name == "RunCommand":
            if is_version_probe(normalized["executable"], normalized["args"]):
                normalized.update(executable="python", args=["--version"])
            else:
                normalized["executable"] = os.path.normcase(normalized["executable"])
                normalized.pop("timeout_seconds", None)
        scope = [access.source, call.function.name, normalized]
        fingerprint = hashlib.sha256(json.dumps(scope, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
        if any(row.turn == self.turn and row.skipped == fingerprint for row in self.records):
            raise ToolInputError("tool_outcome_unknown")
        self._event("tool_started", call_id=call.id, fingerprint=fingerprint,
                    replay_safe=access.operation in (Operation.PURE, Operation.READ, Operation.REMOTE_READ))

    def result(self, message: ToolMessage, *, skipped: str | None = None) -> ToolMessage:
        record = self._record(message, skipped=skipped)
        self._materialize(record)
        self.snapshot()
        assert isinstance(record.message, ToolMessage)
        return record.message

    def recovery(self, action: str, call_id: str) -> None:
        self._event("recovery", call_id=call_id, status=action)

    def _record(self, message: Message, **fields) -> Record:
        model = Record(seq=len(self.records) + 1, turn=self.turn, step=self.step, message=message, **fields)
        row = self._clean(model.model_dump(mode="json", exclude_none=True))
        record = Record.model_validate(row)
        storage.append(self._transcript, row)
        self.records.append(record)
        return record

    def _event(self, kind: str, **fields) -> None:
        event = Event(kind=kind, turn=self.turn, step=self.step, **fields)
        row = event.model_dump(mode="json", exclude_none=True)
        if kind != "metric":
            row = self._clean(row)
        sanitized = Event.model_validate(row)
        storage.append(self._events, row | {"at": now()})
        self.events.append(sanitized)

    def _materialize(self, record: Record) -> None:
        path = self.output_directory / f"tool_{record.seq:06d}.json"
        if not path.exists():
            storage.atomic_bytes(path, storage.encode(record.message.model_dump(mode="json")), replace=False)
        else:
            storage.checked(path)

    def _clean(self, value):
        return redact(value, self._secrets)

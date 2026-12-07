import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import JsonValue
from referencing import Registry

from smooth_code.llm.base import ToolCall, ToolDefinition, ToolMessage
from smooth_code.security.models import ToolAccess
from smooth_code.security.permission_manager import PermissionManager
from smooth_code.tools.base import Tool, ToolInputError
from smooth_code.utils.exceptions import AgentError, ProtocolError, SessionError

type BeforeExecute = Callable[[ToolCall, ToolAccess, dict[str, JsonValue]], None]


@dataclass(frozen=True)
class _Registration:
    tool: Tool
    validator: Draft202012Validator


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = (), *, permissions: PermissionManager | None = None) -> None:
        self._entries: dict[str, _Registration] = {}
        self._permissions = permissions if permissions is not None else PermissionManager()
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._entries:
            raise AgentError("Agent 工具名称重复。")
        definition = tool.definition.model_copy(deep=True)
        if definition.function.parameters is None:
            definition.function.parameters = tool.parameters
        registered = Tool(definition, tool.run, tool.access)
        try:
            Draft202012Validator.check_schema(registered.parameters)
        except SchemaError:
            raise AgentError("Agent 工具参数 Schema 无效。") from None
        validator = Draft202012Validator(registered.parameters, registry=Registry())
        self._entries[tool.name] = _Registration(registered, validator)

    def unregister(self, name: str) -> bool:
        return self._entries.pop(name, None) is not None

    def get(self, name: str) -> Tool | None:
        entry = self._entries.get(name)
        if entry is None:
            return None
        return Tool(entry.tool.definition.model_copy(deep=True), entry.tool.run, entry.tool.access)

    def definitions(self) -> list[ToolDefinition]:
        return [entry.tool.definition.model_copy(deep=True) for entry in self._entries.values()]

    async def dispatch(
        self, call: ToolCall, *, before_execute: BeforeExecute | None = None,
    ) -> ToolMessage:
        entry = self._entries.get(call.function.name)
        if entry is None:
            content = _failure("unknown_tool")
        else:
            try:
                arguments = call.function.parse_arguments()
                for name, field in entry.tool.parameters.get("properties", {}).items():
                    if isinstance(field, dict) and "default" in field and name not in arguments:
                        arguments[name] = deepcopy(field["default"])
                # json.loads can turn an overflowing exponent into infinity.
                json.dumps(arguments, allow_nan=False)
                entry.validator.validate(arguments)
            except (ProtocolError, SchemaValidationError, ValueError, RecursionError):
                content = _failure("invalid_arguments")
            except Exception:
                content = _failure("tool_validation_failed")
            else:
                try:
                    effective, external = await self._permissions.authorize(entry.tool.name, entry.tool.access, arguments)
                except ToolInputError as error:
                    content = _failure(error.code, error.result)
                except Exception:
                    content = _failure("tool_execution_failed")
                else:
                    with self._permissions.execution_scope(external):
                        content = await _execute(entry, call, effective, before_execute)
        return ToolMessage(content=content, tool_call_id=call.id)


async def _execute(
    entry: _Registration, call: ToolCall, arguments: dict[str, JsonValue], before_execute: BeforeExecute | None,
) -> str:
    if before_execute is not None:
        assert entry.tool.access is not None  # Authorization has already checked the declaration.
        try:
            before_execute(call, entry.tool.access, arguments)
        except ToolInputError as error:
            return _failure(error.code, error.result)
    try:
        value = await entry.tool.execute(arguments)
    except ToolInputError as error:
        return _failure(error.code, error.result)
    except SessionError:
        raise
    except Exception:
        return _failure("tool_execution_failed")
    return _encode({"ok": True, "result": value})


def _failure(code: str, result: JsonValue = None) -> str:
    payload: dict[str, JsonValue] = {"ok": False, "error": code}
    if result is not None:
        payload["result"] = result
    return _encode(payload)


def _encode(payload: dict[str, JsonValue]) -> str:
    try:
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        content.encode("utf-8")
    except (TypeError, ValueError, RecursionError, OverflowError):
        return '{"ok": false, "error": "tool_execution_failed"}'
    return content

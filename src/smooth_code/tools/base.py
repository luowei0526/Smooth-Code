from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic import JsonValue

from smooth_code.llm.base import ToolDefinition
from smooth_code.security.models import ToolAccess


@dataclass(frozen=True)
class Tool:
    definition: ToolDefinition
    run: Callable[[dict[str, JsonValue]], Awaitable[JsonValue]]
    access: ToolAccess | None = None

    @property
    def name(self) -> str:
        return self.definition.function.name

    @property
    def description(self) -> str | None:
        return self.definition.function.description

    @property
    def parameters(self) -> dict[str, JsonValue]:
        schema = self.definition.function.parameters
        return schema if schema is not None else {"type": "object", "additionalProperties": False}

    async def execute(self, arguments: dict[str, JsonValue]) -> JsonValue:
        return await self.run(arguments)


class ToolInputError(ValueError):
    def __init__(self, code: str, *, result: JsonValue = None):
        super().__init__(code)
        self.code = code
        self.result = result

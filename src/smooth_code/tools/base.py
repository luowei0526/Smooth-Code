from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic import JsonValue

from smooth_code.llm.base import ToolDefinition


@dataclass(frozen=True)
class Tool:
    definition: ToolDefinition
    run: Callable[[dict[str, JsonValue]], Awaitable[JsonValue]]


class ToolInputError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code

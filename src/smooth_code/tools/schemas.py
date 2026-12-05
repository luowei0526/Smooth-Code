from collections.abc import Awaitable, Callable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from smooth_code.llm.base import FunctionDefinition, ToolDefinition
from smooth_code.security.models import ToolAccess
from smooth_code.tools.base import Tool, ToolInputError

RelativePath = Annotated[str, Field(min_length=1, max_length=4096)]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


def make_tool[Args: Arguments](
    name: str,
    description: str,
    model: type[Args],
    handle: Callable[[Args], Awaitable[JsonValue]],
    *,
    access: ToolAccess,
) -> Tool:
    async def execute(arguments: dict[str, JsonValue]) -> JsonValue:
        try:
            inputs = model.model_validate(arguments)
        except ValidationError:
            raise ToolInputError("invalid_arguments") from None
        try:
            return await handle(inputs)
        except FileNotFoundError:
            raise ToolInputError("not_found") from None
        except FileExistsError:
            raise ToolInputError("already_exists") from None
        except PermissionError:
            raise ToolInputError("permission_denied") from None
        except OSError:
            raise ToolInputError("io_error") from None

    return Tool(
        definition=ToolDefinition(function=FunctionDefinition(
            name=name, description=description, parameters=model.model_json_schema(),
        )),
        run=execute,
        access=access,
    )

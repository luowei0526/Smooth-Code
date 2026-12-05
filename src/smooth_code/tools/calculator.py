import math
from operator import add, mul, sub, truediv
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from smooth_code.llm.base import FunctionDefinition, ToolDefinition
from smooth_code.security.models import Operation, ToolAccess
from smooth_code.tools.base import Tool, ToolInputError

FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]


class CalculatorArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation: Literal["add", "subtract", "multiply", "divide"]
    a: FiniteNumber
    b: FiniteNumber


OPERATIONS = {"add": add, "subtract": sub, "multiply": mul, "divide": truediv}


async def calculate(arguments: dict[str, JsonValue]) -> JsonValue:
    try:
        values = CalculatorArguments.model_validate(arguments)
    except (ValidationError, OverflowError):
        raise ToolInputError("invalid_arguments") from None

    try:
        result = OPERATIONS[values.operation](values.a, values.b)
    except ZeroDivisionError:
        raise ToolInputError("division_by_zero") from None
    if not math.isfinite(result):
        raise ToolInputError("numeric_overflow")
    return result


CALCULATOR = Tool(
    definition=ToolDefinition(function=FunctionDefinition(
        name="calculator",
        description="Calculate a + b, a - b, a × b or a ÷ b using two finite numbers.",
        parameters=CalculatorArguments.model_json_schema(),
    )),
    run=calculate,
    access=ToolAccess(Operation.PURE, parallel_safe=True),
)

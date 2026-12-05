from dataclasses import dataclass, field
from enum import StrEnum

from smooth_code.llm.base import Message


class TurnStatus(StrEnum):
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    STEP_LIMIT = "step_limit"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class TurnState:
    messages: list[Message] = field(default_factory=list)
    steps: int = field(default=0, init=False)
    status: TurnStatus = field(default=TurnStatus.READY, init=False)

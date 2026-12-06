from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from smooth_code.utils.exceptions import TeamError

TaskID = Annotated[str, StringConstraints(pattern=r"^task_[0-9]{3,}$")]
TeamID = Annotated[str, StringConstraints(pattern=r"^team_[0-9a-f]{32}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
SHA = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}([0-9a-f]{24})?$")]
TaskStatus = Literal["pending", "running", "succeeded", "failed", "blocked", "cancelled"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Task(StrictModel):
    task_id: TaskID
    description: Text
    dependencies: list[TaskID]
    acceptance_criteria: Text


class Plan(StrictModel):
    approach: Text
    integration: Text
    tasks: Annotated[list[Task], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_graph(self):
        remaining = {task.task_id: set(task.dependencies) for task in self.tasks}
        if len(remaining) != len(self.tasks):
            raise ValueError("duplicate task IDs")
        for task in self.tasks:
            deps = remaining[task.task_id]
            if len(deps) != len(task.dependencies) or not deps <= remaining.keys():
                raise ValueError("invalid dependency IDs")
        try:
            self.ordered()
        except TeamError as error:
            raise ValueError(str(error)) from None
        return self

    def ordered(self) -> list[Task]:
        remaining = sorted(self.tasks, key=lambda task: task.task_id)
        done = set()
        ordered = []
        while remaining:
            ready = [task for task in remaining if done.issuperset(task.dependencies)]
            if not ready:
                raise TeamError("任务依赖包含环。")
            ordered.extend(ready)
            done.update(task.task_id for task in ready)
            remaining = [task for task in remaining if task.task_id not in done]
        return ordered


class Review(StrictModel):
    accepted: bool
    findings: Text


class TaskProgress(StrictModel):
    assigned_agent: str
    branch: str
    status: TaskStatus = "pending"
    commit: SHA | None = None
    reason: str | None = None
    attempt: Annotated[int, Field(ge=1)] = 1
    worker_session: Annotated[str, StringConstraints(pattern=r"^session_[0-9a-f]{32}$")] | None = None
    mailbox_cursor: Annotated[int, Field(ge=0)] = 0


class TeamMessage(StrictModel):
    sender: str
    recipient: str
    text: Text


class TestApproval(StrictModel):
    commit: SHA
    changes: str
    command: list[str]


class TeamState(StrictModel):
    team_id: TeamID
    repository: str
    base_branch: str
    base: SHA
    plan: Plan
    test_command: list[str]
    tasks: dict[str, TaskProgress]
    status: Literal["proposed", "denied", "running", "failed", "cancelled", "awaiting_verification", "succeeded"] = "running"
    integration_branch: str
    integration_commit: SHA | None = None
    reason: str | None = None
    test_exit_code: int | None = None
    test_log: str | None = None
    session_id: str | None = None
    executable_identity: list[int] | None = None
    integration_attempt: Annotated[int, Field(ge=0)] = 0
    test_attempt: Annotated[int, Field(ge=0)] = 0
    approval: TestApproval | None = None
    messages: list[TeamMessage] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    delivered_events: int = 0


def attempt_name(name: str, attempt: int) -> str:
    return name if attempt <= 1 else f"{name}-retry-{attempt}"


def task_branch(team: str, task: str) -> str:
    return f"smooth-code/{team}/{task}"


def worktree_path(directory: Path, name: str) -> Path:
    return directory / "worktrees" / name

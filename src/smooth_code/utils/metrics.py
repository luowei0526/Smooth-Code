import asyncio
import logging
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from smooth_code.llm.base import TokenUsage

logger = logging.getLogger(__name__)

type Outcome = Literal["started", "succeeded", "failed", "cancelled", "blocked"]
type Category = Literal["llm", "agent_step", "tool", "context", "output_archive", "memory", "subagent"]
_PURPOSES = frozenset({"chat", "agent", "tool_output_summary", "context_summary", "memory_update",
                       "team_plan", "team_review", "team_worker"})
_TOOLS = frozenset({"calculator", "ReadFile", "WriteFile", "EditFile", "DeleteFile", "ListDirectory", "SearchFiles",
                    "SearchText", "ReadToolOutput", "RunCommand", "ReadArchivedMessage", "SearchMemory", "LoadMCP"})


class Metric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    category: Category
    outcome: Outcome
    elapsed_ms: NonNegativeInt | None = None
    attempt: NonNegativeInt | None = None
    input_estimate: NonNegativeInt | None = None
    usage: TokenUsage | None = None
    label: Literal["chat", "agent", "tool_output_summary", "context_summary", "memory_update",
                   "team_plan", "team_review", "team_worker", "calculator", "ReadFile", "WriteFile",
                   "EditFile", "DeleteFile", "ListDirectory", "SearchFiles", "SearchText", "ReadToolOutput", "RunCommand",
                   "ReadArchivedMessage", "SearchMemory", "LoadMCP", "mcp", "other"] | None = None


type Sink = Callable[[Metric], None]
_journal: ContextVar[Sink | None] = ContextVar("metric_journal", default=None)
_display: ContextVar[Sink | None] = ContextVar("metric_display", default=None)


@contextmanager
def observe_metrics(*, journal: Sink | None = None, display: Sink | None = None) -> Iterator[None]:
    journal_token = _journal.set(journal) if journal is not None else None
    display_token = _display.set(display) if display is not None else None
    try:
        yield
    finally:
        if display_token is not None:
            _display.reset(display_token)
        if journal_token is not None:
            _journal.reset(journal_token)


def report(metric: Metric) -> None:
    logger.info("metric %s", metric.model_dump_json(exclude_none=True))
    for sink in (_journal.get(), _display.get()):
        if sink is not None:
            sink(metric)


@dataclass
class TimedOperation:
    outcome: Outcome = "failed"
    usage: TokenUsage | None = None


@contextmanager
def track(
    category: Literal["llm", "tool"], name: str, *, attempt: int | None = None, input_estimate: int | None = None,
) -> Iterator[TimedOperation]:
    allowed = _PURPOSES if category == "llm" else _TOOLS
    label = name if name in allowed else ("mcp" if category == "tool" and name.startswith("mcp_") else "other")
    fields = {"category": category, "label": label, "attempt": attempt}
    report(Metric(**fields, outcome="started", input_estimate=input_estimate))
    started = perf_counter()
    operation = TimedOperation()
    try:
        yield operation
    except (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt):
        operation.outcome = "cancelled"
        raise
    finally:
        report(Metric(**fields, outcome=operation.outcome,
                      elapsed_ms=round(1000 * (perf_counter() - started)), usage=operation.usage))


def summarize(metrics: Iterator[Metric]) -> dict | None:
    counts: Counter[tuple[str, str]] = Counter()
    durations: Counter[str] = Counter()
    estimates = 0
    usage: Counter[str] = Counter()
    usage_responses = 0
    for metric in metrics:
        counts[metric.category, metric.outcome] += 1
        if metric.elapsed_ms is not None:
            durations[metric.category] += metric.elapsed_ms
        if metric.category == "llm":
            estimates += metric.input_estimate or 0
            if metric.usage is not None:
                usage_responses += 1
                usage.update(metric.usage.model_dump(exclude_none=True))
    if not counts:
        return None
    return {
        "llm_attempts": counts["llm", "started"],
        "llm_succeeded": counts["llm", "succeeded"],
        "llm_failed": counts["llm", "failed"], "llm_cancelled": counts["llm", "cancelled"],
        "llm_elapsed_ms": durations["llm"], "estimated_input_tokens": estimates,
        "provider_usage_responses": usage_responses, "provider_tokens": dict(usage) if usage_responses else None,
        "agent_steps": counts["agent_step", "started"],
        "tool_calls": counts["tool", "started"], "tool_succeeded": counts["tool", "succeeded"],
        "tool_failed": counts["tool", "failed"],
        "tool_cancelled": counts["tool", "cancelled"], "tool_elapsed_ms": durations["tool"],
        "context_compactions": counts["context", "succeeded"],
        "output_archives": counts["output_archive", "succeeded"],
        "memory_updates": counts["memory", "succeeded"],
    }

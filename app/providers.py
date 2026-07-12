"""Pluggable answer-provider contract with a no-dependency safe fallback."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Protocol, Sequence, runtime_checkable

from .io import Result, Task


@dataclass(frozen=True, slots=True)
class ProviderContext:
    """Per-task timing context passed to local or remote providers later."""

    task_index: int
    task_count: int
    deadline_monotonic: float

    def seconds_remaining(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())


@dataclass(frozen=True, slots=True)
class BatchProviderContext:
    """One shared timing context for an atomic batch-provider attempt."""

    task_count: int
    deadline_monotonic: float

    def seconds_remaining(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())


@runtime_checkable
class AnswerProvider(Protocol):
    """Minimal interface implemented by every future solving strategy."""

    @property
    def name(self) -> str:
        ...

    def answer(self, task: Task, context: ProviderContext) -> str:
        ...


@runtime_checkable
class BatchAnswerProvider(Protocol):
    """Optional interface for one-call batch solving or batch-level routing.

    Providers may return a partial sequence. The runtime accepts only unique,
    expected task IDs with non-empty string answers and fills every other task
    through the per-task fallback provider.
    """

    @property
    def name(self) -> str:
        ...

    def answer_batch(
        self,
        tasks: Sequence[Task],
        context: BatchProviderContext,
    ) -> Sequence[Result]:
        ...


class SafeFallbackProvider:
    """Last-resort provider that preserves output shape without external calls."""

    name = "safe_fallback"

    def answer(self, task: Task, context: ProviderContext) -> str:
        del task, context
        return "Unable to determine the answer."

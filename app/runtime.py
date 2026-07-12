"""Deadline-aware, per-task-isolated TokenHawk batch runner."""

from __future__ import annotations

from dataclasses import dataclass
import time
from collections.abc import Sequence
from typing import Callable

from .config import RuntimeConfig
from .io import Result, Task, load_tasks, write_results_atomic
from .providers import (
    AnswerProvider,
    BatchAnswerProvider,
    BatchProviderContext,
    ProviderContext,
    SafeFallbackProvider,
)
from .telemetry import Telemetry


Clock = Callable[[], float]
_EMERGENCY_ANSWER = "Unable to determine the answer."


@dataclass(frozen=True, slots=True)
class RunSummary:
    task_count: int
    provider_answers: int
    fallback_answers: int
    deadline_fallbacks: int
    duration_seconds: float


def _valid_answer(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fallback_answer(
    fallback: AnswerProvider,
    task: Task,
    context: ProviderContext,
    telemetry: Telemetry,
) -> str:
    try:
        answer = fallback.answer(task, context)
        if _valid_answer(answer):
            return answer
        telemetry.emit(
            "fallback_invalid_answer",
            task_index=context.task_index,
            error_type="InvalidAnswer",
        )
    except Exception as exc:
        telemetry.emit(
            "fallback_error",
            task_index=context.task_index,
            error_type=type(exc).__name__,
        )
    return _EMERGENCY_ANSWER


def _validated_batch_answers(
    tasks: Sequence[Task],
    candidates: object,
    telemetry: Telemetry,
) -> dict[str, str]:
    """Keep only unique, expected IDs with non-empty string answers."""

    if not isinstance(candidates, Sequence) or isinstance(
        candidates, (str, bytes, bytearray)
    ):
        telemetry.emit("batch_response_invalid", error_type="InvalidSequence")
        return {}

    expected_ids = {task.task_id for task in tasks}
    seen_ids: set[str] = set()
    invalid_ids: set[str] = set()
    answers: dict[str, str] = {}

    for entry_index, candidate in enumerate(candidates):
        if not isinstance(candidate, Result):
            telemetry.emit(
                "batch_entry_invalid",
                entry_index=entry_index,
                error_type="InvalidResult",
            )
            continue

        task_id = candidate.task_id
        if not isinstance(task_id, str) or task_id not in expected_ids:
            telemetry.emit(
                "batch_entry_invalid",
                entry_index=entry_index,
                error_type="UnexpectedTaskId",
            )
            continue

        if task_id in seen_ids:
            invalid_ids.add(task_id)
            answers.pop(task_id, None)
            telemetry.emit(
                "batch_entry_invalid",
                entry_index=entry_index,
                error_type="DuplicateTaskId",
            )
            continue

        seen_ids.add(task_id)
        if not _valid_answer(candidate.answer):
            invalid_ids.add(task_id)
            telemetry.emit(
                "batch_entry_invalid",
                entry_index=entry_index,
                error_type="InvalidAnswer",
            )
            continue

        answers[task_id] = candidate.answer

    for task_id in invalid_ids:
        answers.pop(task_id, None)
    return answers


def _run_batch_provider(
    tasks: Sequence[Task],
    provider: BatchAnswerProvider,
    fallback: AnswerProvider,
    deadline: float,
    telemetry: Telemetry,
    clock: Clock,
) -> tuple[list[Result], int, int, int]:
    results: list[Result] = []
    provider_answers = 0
    fallback_answers = 0
    deadline_fallbacks = 0
    batch_started_at = clock()
    skipped_for_deadline = batch_started_at >= deadline
    answers: dict[str, str] = {}

    if skipped_for_deadline:
        telemetry.emit("batch_skipped", reason="deadline")
    else:
        context = BatchProviderContext(
            task_count=len(tasks),
            deadline_monotonic=deadline,
        )
        try:
            candidates = provider.answer_batch(tuple(tasks), context)
            answers = _validated_batch_answers(tasks, candidates, telemetry)
        except Exception as exc:
            telemetry.emit(
                "batch_provider_error",
                error_type=type(exc).__name__,
            )

    telemetry.emit(
        "batch_finished",
        accepted_count=len(answers),
        elapsed_ms=max(0, round((clock() - batch_started_at) * 1000)),
    )

    for index, task in enumerate(tasks):
        answer = answers.get(task.task_id)
        if answer is not None:
            results.append(Result(task_id=task.task_id, answer=answer))
            provider_answers += 1
            status = "batch_provider"
        else:
            fallback_context = ProviderContext(
                task_index=index,
                task_count=len(tasks),
                deadline_monotonic=deadline,
            )
            answer = _fallback_answer(fallback, task, fallback_context, telemetry)
            results.append(Result(task_id=task.task_id, answer=answer))
            fallback_answers += 1
            if skipped_for_deadline:
                deadline_fallbacks += 1
                status = "deadline_fallback"
            else:
                status = "batch_fallback"

        telemetry.emit(
            "task_finished",
            task_index=index,
            status=status,
        )

    return results, provider_answers, fallback_answers, deadline_fallbacks


def _run_per_task_provider(
    tasks: Sequence[Task],
    provider: AnswerProvider,
    fallback: AnswerProvider,
    deadline: float,
    telemetry: Telemetry,
    clock: Clock,
) -> tuple[list[Result], int, int, int]:
    results: list[Result] = []
    provider_answers = 0
    fallback_answers = 0
    deadline_fallbacks = 0

    for index, task in enumerate(tasks):
        context = ProviderContext(
            task_index=index,
            task_count=len(tasks),
            deadline_monotonic=deadline,
        )
        task_started_at = clock()
        status = "provider"

        if task_started_at >= deadline:
            answer = _fallback_answer(fallback, task, context, telemetry)
            fallback_answers += 1
            deadline_fallbacks += 1
            status = "deadline_fallback"
        else:
            try:
                candidate = provider.answer(task, context)
                if not _valid_answer(candidate):
                    raise ValueError("answer provider returned an invalid answer")
                answer = candidate
                provider_answers += 1
            except Exception as exc:
                telemetry.emit(
                    "provider_error",
                    task_index=index,
                    error_type=type(exc).__name__,
                )
                answer = _fallback_answer(fallback, task, context, telemetry)
                fallback_answers += 1
                status = "provider_fallback"

        results.append(Result(task_id=task.task_id, answer=answer))
        telemetry.emit(
            "task_finished",
            task_index=index,
            status=status,
            elapsed_ms=max(0, round((clock() - task_started_at) * 1000)),
        )

    return results, provider_answers, fallback_answers, deadline_fallbacks


def run_batch(
    config: RuntimeConfig,
    provider: AnswerProvider | BatchAnswerProvider,
    *,
    fallback: AnswerProvider | None = None,
    telemetry: Telemetry | None = None,
    clock: Clock = time.monotonic,
) -> RunSummary:
    """Run every task and write a complete result array unless input is invalid."""

    fallback_provider = SafeFallbackProvider() if fallback is None else fallback
    events = Telemetry() if telemetry is None else telemetry
    started_at = clock()
    deadline = started_at + config.work_budget_seconds
    tasks = load_tasks(config.input_path)

    events.emit(
        "run_started",
        task_count=len(tasks),
        provider_type=type(provider).__name__,
        provider_mode=(
            "batch" if isinstance(provider, BatchAnswerProvider) else "per_task"
        ),
        runtime_seconds=config.runtime_seconds,
        reserve_seconds=config.deadline_reserve_seconds,
        work_budget_seconds=config.work_budget_seconds,
    )

    if isinstance(provider, BatchAnswerProvider):
        results, provider_answers, fallback_answers, deadline_fallbacks = (
            _run_batch_provider(
                tasks,
                provider,
                fallback_provider,
                deadline,
                events,
                clock,
            )
        )
    else:
        results, provider_answers, fallback_answers, deadline_fallbacks = (
            _run_per_task_provider(
                tasks,
                provider,
                fallback_provider,
                deadline,
                events,
                clock,
            )
        )

    # This check happens before opening the destination, so an incomplete or
    # duplicate result set can never replace a previously valid results file.
    write_results_atomic(config.output_path, tasks, results)
    duration_seconds = max(0.0, clock() - started_at)
    summary = RunSummary(
        task_count=len(tasks),
        provider_answers=provider_answers,
        fallback_answers=fallback_answers,
        deadline_fallbacks=deadline_fallbacks,
        duration_seconds=duration_seconds,
    )
    events.emit(
        "run_finished",
        task_count=summary.task_count,
        provider_answers=summary.provider_answers,
        fallback_answers=summary.fallback_answers,
        deadline_fallbacks=summary.deadline_fallbacks,
        duration_ms=round(summary.duration_seconds * 1000),
    )
    return summary

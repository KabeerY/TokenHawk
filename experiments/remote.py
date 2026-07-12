"""Capped, auditable Fireworks protocol experiments.

This module is development-only.  It compares the three remote wire strategies
that matter to TokenHawk while keeping the scored-call boundary explicit:

* one natural-answer batch containing every task;
* one natural-answer batch per task category; and
* one typed-kernel batch per category, rendered locally.

The caller supplies a :class:`~app.fireworks.FireworksClient` and the global
:class:`~experiments.budget.BudgetLedger`.  A ledger check happens immediately
before every client completion.  The corresponding call is then recorded once,
including failed calls (zero usage when no provider usage was available).

Artifacts contain aggregate rubrics, usage, sanitized failure metadata, and
per-task check outcomes needed to diagnose a paid call. They never contain
task prompts, model answers, response bodies, credentials, or exception
messages.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Protocol

from app.fireworks import ChatCompletion, FireworksHTTPError, TokenUsage
from app.io import Result, Task
from app.kernel_render import render_kernel_answers
from app.protocols import (
    KernelCategory,
    ProtocolPrompt,
    build_compact_natural_batch,
    build_indexed_natural_batch,
    build_typed_kernel_batch,
    parse_kernel_answers,
    parse_indexed_natural_answers,
    parse_natural_answers,
)
from eval.schema import DatasetSplit, EvalTask
from experiments.budget import BudgetExceeded, BudgetLedger, BudgetUsage
from experiments.runner import BenchmarkConfig, BenchmarkError, load_eval_tasks, run_benchmark


GLOBAL_MAX_CALLS = 48
GLOBAL_MAX_TOTAL_TOKENS = 100_000
_ALLOWED_SPLITS = frozenset(
    {DatasetSplit.RETIRED, DatasetSplit.DEV, DatasetSplit.CAL}
)
_PARSER_STAGES = frozenset({"parse", "render"})
_SAFE_FINISH_REASONS = frozenset(
    {"stop", "length", "content_filter", "tool_calls", "function_call"}
)
_SAFE_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+\-]{0,199}\Z")


class RemoteExperimentError(ValueError):
    """The remote experiment configuration or dataset is unsafe."""


class RemoteVariant(str, Enum):
    """Remote protocols compared by the capped development harness."""

    NATURAL_ALL = "natural_all_task_batch"
    INDEXED_ALL = "indexed_all_task_batch"
    NATURAL_BY_CATEGORY = "natural_same_category_batches"
    KERNEL_BY_CATEGORY = "typed_kernel_same_category_batches"


class CompletionClient(Protocol):
    """Small injectable surface implemented by :class:`FireworksClient`."""

    def complete_protocol(
        self,
        *,
        model: str,
        prompt: ProtocolPrompt,
        timeout_seconds: float = 60.0,
    ) -> ChatCompletion:
        ...


def _safe_label(value: str, fallback: str) -> str:
    """Retain ordinary model/experiment IDs without persisting arbitrary text."""

    if isinstance(value, str) and _SAFE_LABEL.fullmatch(value):
        return value
    return fallback


def _validate_positive_int(value: int, name: str, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise RemoteExperimentError(f"{name} must be an integer in [1, {maximum}]")


@dataclass(frozen=True, slots=True)
class RemoteExperimentConfig:
    """Configuration for one bounded protocol comparison run."""

    experiment_name: str
    model: str
    variant: RemoteVariant
    max_calls: int = 8
    max_total_tokens: int = 20_000
    max_tokens_per_call: int = 2048
    timeout_seconds: float = 90.0
    benchmark_timeout_seconds: float = 555.0
    pass_rate: float = 0.80
    pass_k: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.variant, RemoteVariant):
            try:
                object.__setattr__(self, "variant", RemoteVariant(self.variant))
            except (TypeError, ValueError) as exc:
                raise RemoteExperimentError("unsupported remote experiment variant") from exc
        if _SAFE_LABEL.fullmatch(self.experiment_name) is None:
            raise RemoteExperimentError("experiment_name contains unsafe characters")
        if _SAFE_LABEL.fullmatch(self.model) is None:
            raise RemoteExperimentError("model contains unsafe characters")
        _validate_positive_int(self.max_calls, "max_calls", GLOBAL_MAX_CALLS)
        _validate_positive_int(
            self.max_total_tokens,
            "max_total_tokens",
            GLOBAL_MAX_TOTAL_TOKENS,
        )
        _validate_positive_int(self.max_tokens_per_call, "max_tokens_per_call", 8192)
        for name, value, upper in (
            ("timeout_seconds", self.timeout_seconds, 180.0),
            ("benchmark_timeout_seconds", self.benchmark_timeout_seconds, 600.0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.1 <= float(value) <= upper
            ):
                raise RemoteExperimentError(f"{name} must be finite and in [0.1, {upper}]")
        if (
            isinstance(self.pass_rate, bool)
            or not isinstance(self.pass_rate, (int, float))
            or not math.isfinite(float(self.pass_rate))
            or not 0 < float(self.pass_rate) <= 1
        ):
            raise RemoteExperimentError("pass_rate must lie in (0, 1]")
        if self.pass_k is not None and (
            isinstance(self.pass_k, bool)
            or not isinstance(self.pass_k, int)
            or self.pass_k < 0
        ):
            raise RemoteExperimentError("pass_k must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class CallRecord:
    """Sanitized facts retained for one attempted completion."""

    category: str | None
    task_count: int
    success: bool
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str | None
    failure_stage: str | None
    error_type: str | None


@dataclass(slots=True)
class _RunBudget:
    max_calls: int
    max_total_tokens: int
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider_total_tokens: int = 0

    def assert_can_call(self, estimated_total_tokens: int) -> None:
        if self.calls + 1 > self.max_calls:
            raise BudgetExceeded(
                f"per-run call budget exhausted: {self.calls}/{self.max_calls}"
            )
        if self.provider_total_tokens + estimated_total_tokens > self.max_total_tokens:
            raise BudgetExceeded("per-run estimated token budget would be exceeded")

    def record(self, usage: TokenUsage) -> None:
        # The preflight estimate is deliberately an upper bound for ordinary
        # tokenizer accounting.  Still fail closed if a provider reports an
        # unexpected larger total.
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.provider_total_tokens += usage.total_tokens
        if self.calls > self.max_calls or self.provider_total_tokens > self.max_total_tokens:
            raise BudgetExceeded("provider-reported usage exceeded the per-run budget")


def _path_mentions_blind(path: Path) -> bool:
    raw = str(path).casefold()
    try:
        resolved = str(path.expanduser().resolve(strict=False)).casefold()
    except OSError:
        resolved = raw
    return "blind" in raw or "blind" in resolved


def _validate_eval_tasks(tasks: Sequence[EvalTask]) -> tuple[EvalTask, ...]:
    if isinstance(tasks, (str, bytes, bytearray)) or not isinstance(tasks, Sequence):
        raise RemoteExperimentError("tasks must be a sequence of EvalTask values")
    checked = tuple(tasks)
    if not checked:
        raise RemoteExperimentError("remote experiment dataset is empty")
    if any(not isinstance(task, EvalTask) for task in checked):
        raise RemoteExperimentError("remote experiment dataset contains a non-EvalTask")
    identifiers = [task.task_id for task in checked]
    if len(identifiers) != len(set(identifiers)):
        raise RemoteExperimentError("remote experiment dataset contains duplicate task IDs")
    unsafe = sorted({task.split.value for task in checked if task.split not in _ALLOWED_SPLITS})
    if unsafe:
        raise RemoteExperimentError(
            "remote experiments permit only public/retired, dev, and cal splits"
        )
    return checked


def load_remote_eval_tasks(path: str | Path) -> tuple[EvalTask, ...]:
    """Load a public/dev/cal dataset and refuse every path mentioning blind."""

    source = Path(path)
    if _path_mentions_blind(source):
        raise RemoteExperimentError("blind datasets are forbidden in remote experiments")
    try:
        tasks = load_eval_tasks(source)
    except BenchmarkError:
        raise
    return _validate_eval_tasks(tasks)


def _estimate_token_ceiling(prompt: ProtocolPrompt) -> int:
    """Conservative preflight bound used by both global and per-run ledgers.

    UTF-8 byte count bounds ordinary byte-fallback tokenizers.  Fixed padding
    covers chat framing and the optional response-format object; the requested
    completion limit bounds completion usage.
    """

    message_bytes = sum(
        len(message["role"].encode("utf-8"))
        + len(message["content"].encode("utf-8"))
        for message in prompt.messages
    )
    format_bytes = 0
    if prompt.response_format is not None:
        format_bytes = len(
            json.dumps(
                dict(prompt.response_format),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
    framing_padding = 256 + 64 * len(prompt.messages)
    return message_bytes + format_bytes + framing_padding + prompt.max_tokens


def _finish_reason(value: str | None) -> str | None:
    if value is None:
        return None
    return value if value in _SAFE_FINISH_REASONS else "other"


def _category_groups(tasks: Sequence[EvalTask]) -> tuple[tuple[EvalTask, ...], ...]:
    grouped: dict[str, list[EvalTask]] = defaultdict(list)
    for task in tasks:
        grouped[task.category.value].append(task)
    return tuple(tuple(grouped[key]) for key in sorted(grouped))


class RemoteExperimentProvider:
    """A batch provider whose every remote attempt is budgeted and audited."""

    def __init__(
        self,
        *,
        client: CompletionClient,
        ledger: BudgetLedger,
        config: RemoteExperimentConfig,
        eval_tasks: Sequence[EvalTask],
    ) -> None:
        if not isinstance(ledger, BudgetLedger):
            raise RemoteExperimentError("ledger must be a BudgetLedger")
        if ledger.max_calls > GLOBAL_MAX_CALLS or ledger.max_total_tokens > GLOBAL_MAX_TOTAL_TOKENS:
            raise RemoteExperimentError("global ledger exceeds the fixed 48-call/100000-token cap")
        self.client = client
        self.ledger = ledger
        self.config = config
        self.eval_tasks = _validate_eval_tasks(eval_tasks)
        self.name = f"fireworks_{config.variant.value}"
        self.records: list[CallRecord] = []
        self.run_budget = _RunBudget(config.max_calls, config.max_total_tokens)
        self.global_before = ledger.usage()
        self.budget_blocked_type: str | None = None
        self.deadline_blocked = False

    def _record_attempt(
        self,
        *,
        category: str | None,
        task_count: int,
        usage: TokenUsage,
        success: bool,
        finish_reason: str | None,
        failure_stage: str | None,
        error_type: str | None,
    ) -> None:
        record = CallRecord(
            category=category,
            task_count=task_count,
            success=success,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            finish_reason=_finish_reason(finish_reason),
            failure_stage=failure_stage,
            error_type=error_type,
        )
        # Append before persistent accounting so diagnostics still know that a
        # provider attempt occurred if a racing process exhausts the ledger.
        self.records.append(record)
        self.ledger.record_call(
            experiment=self.config.experiment_name,
            mode=self.config.variant.value,
            model=_safe_label(self.config.model, "redacted-model"),
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            provider_total_tokens=usage.total_tokens,
            success=success,
        )
        self.run_budget.record(usage)

    def _complete_group(
        self,
        *,
        tasks: tuple[Task, ...],
        category: KernelCategory | None,
        category_label: str | None,
        indexed: bool,
        timeout_seconds: float,
    ) -> tuple[Result, ...]:
        if indexed:
            prompt = build_indexed_natural_batch(
                tasks,
                max_tokens=self.config.max_tokens_per_call,
            )
        elif category is None:
            prompt = build_compact_natural_batch(
                tasks,
                max_tokens=self.config.max_tokens_per_call,
            )
        else:
            prompt = build_typed_kernel_batch(
                tasks,
                category,
                max_tokens=self.config.max_tokens_per_call,
            )

        estimated = _estimate_token_ceiling(prompt)
        # Both checks occur after prompt construction and immediately before
        # the one retry-free client completion used by the CLI.
        self.run_budget.assert_can_call(estimated)
        self.ledger.assert_can_call(estimated_total_tokens=estimated)

        usage = TokenUsage(0, 0, 0)
        finish_reason: str | None = None
        stage = "provider"
        success = False
        error_type: str | None = None
        results: tuple[Result, ...] = ()
        try:
            completion = self.client.complete_protocol(
                model=self.config.model,
                prompt=prompt,
                timeout_seconds=timeout_seconds,
            )
            if not isinstance(completion, ChatCompletion):
                raise TypeError("completion client returned an invalid value")
            usage = completion.usage
            finish_reason = completion.finish_reason
            if finish_reason == "length":
                raise RemoteExperimentError(
                    "provider completion reached its output-token limit"
                )
            stage = "parse"
            if indexed:
                results = parse_indexed_natural_answers(
                    completion.text,
                    prompt.expected_task_ids,
                )
            elif category is None:
                results = parse_natural_answers(
                    completion.text,
                    prompt.expected_task_ids,
                )
            else:
                kernels = parse_kernel_answers(
                    completion.text,
                    prompt.expected_task_ids,
                    category,
                )
                stage = "render"
                results = render_kernel_answers(kernels, tasks=tasks)
            success = True
            stage = "complete"
        except Exception as exc:
            # Persist only the class name. Provider bodies and exception text
            # can contain prompts, answers, endpoints, or credentials.
            error_type = (
                f"FireworksHTTPError:{exc.status_code}"
                if isinstance(exc, FireworksHTTPError)
                else type(exc).__name__
            )
            results = ()
        self._record_attempt(
            category=category_label,
            task_count=len(tasks),
            usage=usage,
            success=success,
            finish_reason=finish_reason,
            failure_stage=None if success else stage,
            error_type=error_type,
        )
        return results

    def answer_batch(self, tasks: Sequence[Task], context: object) -> tuple[Result, ...]:
        task_tuple = tuple(tasks)
        expected = tuple(Task(item.task_id, item.prompt) for item in self.eval_tasks)
        if task_tuple != expected:
            raise RemoteExperimentError("benchmark/provider task mismatch")

        if self.config.variant in {
            RemoteVariant.NATURAL_ALL,
            RemoteVariant.INDEXED_ALL,
        }:
            groups = (self.eval_tasks,)
        else:
            groups = _category_groups(self.eval_tasks)

        answer_results: list[Result] = []
        for group in groups:
            seconds_remaining = getattr(context, "seconds_remaining", lambda: 0.0)()
            timeout = min(float(self.config.timeout_seconds), float(seconds_remaining))
            if timeout < 0.1:
                self.deadline_blocked = True
                break
            provider_tasks = tuple(Task(task.task_id, task.prompt) for task in group)
            category: KernelCategory | None = None
            category_label: str | None = None
            if self.config.variant is RemoteVariant.KERNEL_BY_CATEGORY:
                category = KernelCategory(group[0].category.value)
                category_label = category.value
            elif self.config.variant is RemoteVariant.NATURAL_BY_CATEGORY:
                category_label = group[0].category.value
            try:
                answer_results.extend(
                    self._complete_group(
                        tasks=provider_tasks,
                        category=category,
                        category_label=category_label,
                        indexed=self.config.variant is RemoteVariant.INDEXED_ALL,
                        timeout_seconds=timeout,
                    )
                )
            except BudgetExceeded:
                self.budget_blocked_type = "BudgetExceeded"
                break
        return tuple(answer_results)


def _usage_artifact(records: Sequence[CallRecord]) -> dict[str, int]:
    return {
        "calls": len(records),
        "successful_calls": sum(record.success for record in records),
        "failed_calls": sum(not record.success for record in records),
        "prompt_tokens": sum(record.prompt_tokens for record in records),
        "completion_tokens": sum(record.completion_tokens for record in records),
        "total_tokens": sum(record.total_tokens for record in records),
    }


def _failure_artifact(
    records: Sequence[CallRecord], *, parser_only: bool
) -> dict[str, object]:
    failures = [
        record
        for record in records
        if not record.success
        and ((record.failure_stage in _PARSER_STAGES) is parser_only)
    ]
    return {
        "count": len(failures),
        "affected_task_count": sum(record.task_count for record in failures),
        "by_stage": dict(
            sorted(Counter(record.failure_stage or "unknown" for record in failures).items())
        ),
        "by_error_type": dict(
            sorted(Counter(record.error_type or "unknown" for record in failures).items())
        ),
    }


def _budget_usage_dict(usage: BudgetUsage) -> dict[str, int]:
    return {
        "calls": usage.calls,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def run_remote_experiment(
    tasks: Sequence[EvalTask],
    *,
    client: CompletionClient,
    ledger: BudgetLedger,
    config: RemoteExperimentConfig,
) -> dict[str, object]:
    """Run one capped Fireworks protocol experiment and return a safe artifact."""

    checked = _validate_eval_tasks(tasks)
    if config.pass_k is not None and config.pass_k > len(checked):
        raise RemoteExperimentError("pass_k cannot exceed task count")
    provider = RemoteExperimentProvider(
        client=client,
        ledger=ledger,
        config=config,
        eval_tasks=checked,
    )
    artifact = run_benchmark(
        checked,
        provider,
        config=BenchmarkConfig(
            timeout_seconds=config.benchmark_timeout_seconds,
            pass_rate=float(config.pass_rate),
            pass_k=config.pass_k,
            # A paid call must leave enough sanitized evidence to understand
            # rubric misses without repeating the call. Task records contain
            # IDs/check booleans only, never prompts or model answers.
            include_task_records=True,
        ),
    )
    records = tuple(provider.records)
    artifact["schema_version"] = 2
    artifact["remote_experiment"] = {
        "name": _safe_label(config.experiment_name, "redacted-experiment"),
        "variant": config.variant.value,
        "model": _safe_label(config.model, "redacted-model"),
        "caps": {
            "global_max_calls": ledger.max_calls,
            "global_max_total_tokens": ledger.max_total_tokens,
            "run_max_calls": config.max_calls,
            "run_max_total_tokens": config.max_total_tokens,
            "max_tokens_per_call": config.max_tokens_per_call,
        },
        "usage": _usage_artifact(records),
        "parser_failures": _failure_artifact(records, parser_only=True),
        "call_failures": _failure_artifact(records, parser_only=False),
        "budget": {
            "blocked_type": provider.budget_blocked_type,
            "deadline_blocked": provider.deadline_blocked,
            "global_before": _budget_usage_dict(provider.global_before),
            "global_after": _budget_usage_dict(ledger.usage()),
        },
        "calls": [
            {
                "index": index,
                "category": record.category,
                "task_count": record.task_count,
                "success": record.success,
                "usage": {
                    "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens,
                    "total_tokens": record.total_tokens,
                },
                "finish_reason": record.finish_reason,
                "failure_stage": record.failure_stage,
                "error_type": record.error_type,
            }
            for index, record in enumerate(records, start=1)
        ],
    }
    return artifact


__all__ = [
    "GLOBAL_MAX_CALLS",
    "GLOBAL_MAX_TOTAL_TOKENS",
    "RemoteExperimentConfig",
    "RemoteExperimentError",
    "RemoteExperimentProvider",
    "RemoteVariant",
    "load_remote_eval_tasks",
    "run_remote_experiment",
]

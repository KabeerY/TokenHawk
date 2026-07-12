"""In-process benchmark runner for TokenHawk answer providers.

The runner deliberately separates evaluation from the submitted container
runtime.  It invokes a :class:`~app.providers.BatchAnswerProvider` directly,
grades returned answers with the local rubric machinery, and emits aggregate
artifacts that omit prompts and answers by default.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from app.io import Result, Task
from app.providers import BatchAnswerProvider, BatchProviderContext
from eval.grading import AssessmentKind, BatchScore, ScoreResult, grade_batch
from eval.schema import EvalTask


class BenchmarkError(ValueError):
    """Raised when a benchmark dataset or configuration is invalid."""


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Controls one in-process provider evaluation."""

    timeout_seconds: float = 555.0
    pass_rate: float = 0.80
    pass_k: int | None = None
    include_task_records: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise BenchmarkError("timeout_seconds must be positive and finite")
        if not math.isfinite(self.pass_rate) or not 0 < self.pass_rate <= 1:
            raise BenchmarkError("pass_rate must lie in (0, 1]")
        if self.pass_k is not None and self.pass_k < 0:
            raise BenchmarkError("pass_k must be non-negative")


def _read_json_payload(path: Path) -> list[Mapping[str, Any]]:
    """Read either EvalTask JSONL or a sealed ``{"tasks": [...]}`` file."""

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise BenchmarkError(f"dataset does not exist: {path}") from exc
    except UnicodeDecodeError as exc:
        raise BenchmarkError("dataset must be valid UTF-8") from exc
    except OSError as exc:
        raise BenchmarkError(
            f"dataset could not be read: {type(exc).__name__}"
        ) from exc
    if not text.strip():
        raise BenchmarkError("dataset is empty")

    # A sealed development/calibration artifact is a single JSON object.
    # JSONL is attempted when decoding the whole file reports extra data.
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        rows: list[Mapping[str, Any]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchmarkError(
                    f"invalid JSONL at line {line_number}"
                ) from exc
            if not isinstance(item, Mapping):
                raise BenchmarkError(
                    f"JSONL line {line_number} must be an object"
                )
            rows.append(item)
        return rows

    if isinstance(payload, Mapping):
        raw_tasks = payload.get("tasks")
        if raw_tasks is None:
            # A valid one-record JSONL file is also valid standalone JSON.
            return [payload]
        if not isinstance(raw_tasks, list):
            raise BenchmarkError("JSON dataset tasks field must be an array")
        if any(not isinstance(item, Mapping) for item in raw_tasks):
            raise BenchmarkError("every tasks entry must be an object")
        return list(raw_tasks)
    if isinstance(payload, list):
        if any(not isinstance(item, Mapping) for item in payload):
            raise BenchmarkError("every dataset entry must be an object")
        return list(payload)
    raise BenchmarkError("dataset root must be an object, array, or JSONL stream")


def load_eval_tasks(path: str | Path) -> tuple[EvalTask, ...]:
    """Load serialized :class:`EvalTask` rows and enforce unique task IDs."""

    source = Path(path)
    tasks: list[EvalTask] = []
    seen: set[str] = set()
    for index, row in enumerate(_read_json_payload(source), start=1):
        try:
            task = EvalTask.from_dict(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchmarkError(f"invalid EvalTask at record {index}") from exc
        if task.task_id in seen:
            raise BenchmarkError(f"duplicate task_id: {task.task_id}")
        seen.add(task.task_id)
        tasks.append(task)
    if not tasks:
        raise BenchmarkError("dataset contains no tasks")
    return tuple(tasks)


def _dataset_fingerprint(tasks: Sequence[EvalTask]) -> str:
    canonical = json.dumps(
        [task.to_dict() for task in tasks],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _safe_provider_name(provider: BatchAnswerProvider) -> str:
    raw = getattr(provider, "name", provider.__class__.__name__)
    name = raw if isinstance(raw, str) else provider.__class__.__name__
    name = name.strip()[:80]
    if not name or re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None:
        return provider.__class__.__name__[:80]
    return name


@dataclass(frozen=True, slots=True)
class _NormalizedResults:
    answers: Mapping[str, str]
    unexpected_count: int
    duplicate_count: int
    invalid_count: int


def _normalize_results(
    tasks: Sequence[EvalTask], candidates: object
) -> _NormalizedResults:
    """Apply the submitted runtime's conservative batch-response semantics."""

    if not isinstance(candidates, Sequence) or isinstance(
        candidates, (str, bytes, bytearray)
    ):
        return _NormalizedResults({}, 0, 0, 1)
    expected = {task.task_id for task in tasks}
    answers: dict[str, str] = {}
    seen: set[str] = set()
    invalidated: set[str] = set()
    unexpected = duplicate = invalid = 0
    for candidate in candidates:
        if not isinstance(candidate, Result):
            invalid += 1
            continue
        task_id = candidate.task_id
        if not isinstance(task_id, str) or task_id not in expected:
            unexpected += 1
            continue
        if task_id in seen:
            duplicate += 1
            invalidated.add(task_id)
            answers.pop(task_id, None)
            continue
        seen.add(task_id)
        if not isinstance(candidate.answer, str) or not candidate.answer.strip():
            invalid += 1
            invalidated.add(task_id)
            continue
        answers[task_id] = candidate.answer
    for task_id in invalidated:
        answers.pop(task_id, None)
    return _NormalizedResults(answers, unexpected, duplicate, invalid)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _check_metrics(results: Sequence[ScoreResult]) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for kind in AssessmentKind:
        checks = [
            check
            for result in results
            for check in result.checks
            if check.kind is kind
        ]
        passed = sum(check.passed for check in checks)
        metrics[kind.value] = {
            "passed": passed,
            "total": len(checks),
            "accuracy": _ratio(passed, len(checks)),
        }
    return metrics


def _score_metrics(results: Sequence[ScoreResult]) -> dict[str, Any]:
    task_count = len(results)
    rubric_passes = sum(result.rubric_pass for result in results)
    verified_passes = sum(result.verified_correct is True for result in results)
    verified_failures = sum(result.verified_correct is False for result in results)
    review_needed = sum(result.verified_correct is None for result in results)
    verified_total = verified_passes + verified_failures
    return {
        # ``accuracy`` is explicitly a deterministic rubric proxy.  The
        # tri-state fields preserve the distinction between proof and review.
        "accuracy": _ratio(rubric_passes, task_count),
        "accuracy_basis": "rubric_pass_proxy",
        "rubric_pass_count": rubric_passes,
        "verified_pass_count": verified_passes,
        "verified_fail_count": verified_failures,
        "review_needed_count": review_needed,
        "verified_accuracy": _ratio(verified_passes, verified_total),
        "checks": _check_metrics(results),
    }


def _category_metrics(
    tasks: Sequence[EvalTask],
    score: BatchScore,
    answers: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    score_by_id = {result.task_id: result for result in score.results}
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({task.category.value for task in tasks}):
        category_tasks = [task for task in tasks if task.category.value == category]
        category_results = [score_by_id[task.task_id] for task in category_tasks]
        answered = sum(task.task_id in answers for task in category_tasks)
        categories[category] = {
            "task_count": len(category_tasks),
            "answered_count": answered,
            "coverage": _ratio(answered, len(category_tasks)),
            **_score_metrics(category_results),
        }
    return categories


def _task_records(
    tasks: Sequence[EvalTask], score: BatchScore, answers: Mapping[str, str]
) -> list[dict[str, Any]]:
    by_id = {result.task_id: result for result in score.results}
    records: list[dict[str, Any]] = []
    for task in tasks:
        result = by_id[task.task_id]
        records.append(
            {
                "task_id": task.task_id,
                "category": task.category.value,
                "family_id": task.family_id,
                "answered": task.task_id in answers,
                "rubric_pass": result.rubric_pass,
                "verified_correct": result.verified_correct,
                "verdict": result.verdict.value,
                "check_fraction": result.check_fraction,
                "checks": [
                    {
                        "name": check.name,
                        "passed": check.passed,
                        "kind": check.kind.value,
                    }
                    for check in result.checks
                ],
            }
        )
    return records


def run_benchmark(
    tasks: Sequence[EvalTask],
    provider: BatchAnswerProvider,
    *,
    config: BenchmarkConfig | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run and grade one provider batch without invoking a container or CLI."""

    chosen = BenchmarkConfig() if config is None else config
    task_tuple = tuple(tasks)
    if not task_tuple:
        raise BenchmarkError("cannot benchmark an empty task sequence")
    ids = [task.task_id for task in task_tuple]
    if len(ids) != len(set(ids)):
        raise BenchmarkError("benchmark contains duplicate task IDs")
    if chosen.pass_k is not None and chosen.pass_k > len(task_tuple):
        raise BenchmarkError("pass_k cannot exceed task count")

    provider_tasks = tuple(Task(task.task_id, task.prompt) for task in task_tuple)
    started = clock()
    context = BatchProviderContext(
        task_count=len(provider_tasks),
        # BatchProviderContext measures against time.monotonic internally.
        # Keep its clock domain independent from the injectable metrics clock.
        deadline_monotonic=time.monotonic() + chosen.timeout_seconds,
    )
    provider_error: str | None = None
    try:
        candidates: object = provider.answer_batch(provider_tasks, context)
    except Exception as exc:
        # Exception text can contain request bodies, prompts, endpoints, or
        # credentials.  Persist only the exception type.
        provider_error = type(exc).__name__
        candidates = ()
    duration = max(0.0, clock() - started)

    normalized = _normalize_results(task_tuple, candidates)
    score = grade_batch(
        task_tuple,
        normalized.answers,
        pass_rate=chosen.pass_rate,
        pass_k=chosen.pass_k,
    )
    answered_count = len(normalized.answers)
    split_counts = Counter(task.split.value for task in task_tuple)
    category_counts = Counter(task.category.value for task in task_tuple)

    artifact: dict[str, Any] = {
        "schema_version": 1,
        "dataset": {
            "fingerprint_sha256": _dataset_fingerprint(task_tuple),
            "task_count": len(task_tuple),
            "split_counts": dict(sorted(split_counts.items())),
            "category_counts": dict(sorted(category_counts.items())),
        },
        "provider": {
            "name": _safe_provider_name(provider),
            "error_type": provider_error,
        },
        "runtime": {
            "duration_seconds": duration,
            "timeout_seconds": chosen.timeout_seconds,
        },
        "coverage": {
            "answered_count": answered_count,
            "task_count": len(task_tuple),
            "rate": _ratio(answered_count, len(task_tuple)),
            "unexpected_result_count": normalized.unexpected_count,
            "duplicate_result_count": normalized.duplicate_count,
            "invalid_result_count": normalized.invalid_count,
        },
        "overall": _score_metrics(score.results),
        "gate": {
            "pass_rate": chosen.pass_rate,
            "required_correct": score.required_correct,
            "rubric_proxy_correct": score.rubric_pass_count,
            "batch_pass": score.rubric_proxy_pass,
            "confirmed_pass": score.confirmed_pass,
            "possible_pass": score.possible_pass,
        },
        "categories": _category_metrics(task_tuple, score, normalized.answers),
    }
    if chosen.include_task_records:
        artifact["tasks"] = _task_records(task_tuple, score, normalized.answers)
    return artifact


def write_benchmark_artifact(path: str | Path, artifact: Mapping[str, Any]) -> None:
    """Atomically write a compact, standards-compliant JSON artifact."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            artifact,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass


__all__ = [
    "BenchmarkConfig",
    "BenchmarkError",
    "load_eval_tasks",
    "run_benchmark",
    "write_benchmark_artifact",
]

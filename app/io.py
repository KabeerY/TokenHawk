"""Strict judge-contract input and atomic output handling."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Sequence


class ContractError(ValueError):
    """Raised when input or output violates the judge-visible JSON contract."""


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    prompt: str


@dataclass(frozen=True, slots=True)
class Result:
    task_id: str
    answer: str


def _reject_nonstandard_constant(value: str) -> None:
    raise ContractError(f"non-standard JSON number is not permitted: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON object field: {key}")
        result[key] = value
    return result


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                parse_constant=_reject_nonstandard_constant,
                object_pairs_hook=_unique_object,
            )
    except FileNotFoundError as exc:
        raise ContractError(f"input file does not exist: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ContractError("input must be valid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(
            f"input is not valid JSON at line {exc.lineno}, column {exc.colno}"
        ) from exc
    except OSError as exc:
        raise ContractError(f"input could not be read: {type(exc).__name__}") from exc


def load_tasks(path: Path | str) -> list[Task]:
    """Load and validate the exact public task schema.

    A valid file is a JSON array. Every element must contain exactly two
    non-empty string fields, ``task_id`` and ``prompt``. Task IDs must be
    unique; silently overwriting a duplicate could produce an invalid result
    set, so duplicates are fatal before inference begins.
    """

    source = Path(path)
    payload = _load_json(source)
    if not isinstance(payload, list):
        raise ContractError("tasks.json root must be a JSON array")

    tasks: list[Task] = []
    seen_ids: set[str] = set()
    expected_keys = {"task_id", "prompt"}

    for index, item in enumerate(payload):
        location = f"tasks[{index}]"
        if not isinstance(item, dict):
            raise ContractError(f"{location} must be a JSON object")
        actual_keys = set(item)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            details: list[str] = []
            if missing:
                details.append(f"missing fields {missing}")
            if extra:
                details.append(f"unexpected fields {extra}")
            raise ContractError(f"{location} has " + " and ".join(details))

        task_id = item["task_id"]
        prompt = item["prompt"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise ContractError(f"{location}.task_id must be a non-empty string")
        if task_id != task_id.strip():
            raise ContractError(f"{location}.task_id must not have surrounding whitespace")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ContractError(f"{location}.prompt must be a non-empty string")
        if task_id in seen_ids:
            raise ContractError(f"duplicate task_id: {task_id}")

        seen_ids.add(task_id)
        tasks.append(Task(task_id=task_id, prompt=prompt))

    return tasks


def validate_results(tasks: Sequence[Task], results: Sequence[Result]) -> None:
    """Prove that results contain every input ID exactly once and no others."""

    expected = [task.task_id for task in tasks]
    actual = [result.task_id for result in results]

    if len(expected) != len(set(expected)):
        raise ContractError("input tasks contain duplicate task IDs")
    if len(actual) != len(set(actual)):
        raise ContractError("results contain duplicate task IDs")
    if len(actual) != len(expected):
        raise ContractError(
            f"result count mismatch: expected {len(expected)}, received {len(actual)}"
        )

    expected_set = set(expected)
    actual_set = set(actual)
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    if missing or unexpected:
        raise ContractError(
            f"result task IDs mismatch: missing={missing}, unexpected={unexpected}"
        )

    for index, result in enumerate(results):
        if not isinstance(result.task_id, str) or not result.task_id:
            raise ContractError(f"results[{index}].task_id must be a non-empty string")
        if not isinstance(result.answer, str) or not result.answer.strip():
            raise ContractError(f"results[{index}].answer must be a non-empty string")


def _result_payload(results: Iterable[Result]) -> list[dict[str, str]]:
    return [{"task_id": item.task_id, "answer": item.answer} for item in results]


def write_results_atomic(
    path: Path | str, tasks: Sequence[Task], results: Sequence[Result]
) -> None:
    """Validate and atomically replace ``results.json`` on the same filesystem."""

    destination = Path(path)
    validate_results(tasks, results)

    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(
                _result_payload(results),
                handle,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None
    except (OSError, TypeError, ValueError) as exc:
        raise ContractError(f"results could not be written: {type(exc).__name__}") from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

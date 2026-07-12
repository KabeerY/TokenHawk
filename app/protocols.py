"""Compact, lossless wire protocols for remote answer experiments.

The task side is deliberately boring JSON: every prompt is serialized as an
unmodified string value.  We compress repeated instructions and answer shape,
never the unique task content.  Responses are JSON objects keyed by exact task
IDs, which is both shorter than repeated ``{"id": ...}`` records and safe for
IDs containing punctuation or whitespace characters.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .io import Result, Task


class ProtocolError(ValueError):
    """Raised when a protocol request or response is malformed."""


class KernelCategory(str, Enum):
    """The eight judged task families and their typed answer kernels."""

    FACTUAL = "factual_knowledge"
    MATH = "mathematical_reasoning"
    SENTIMENT = "sentiment_classification"
    SUMMARY = "text_summarization"
    NER = "named_entity_recognition"
    DEBUG = "code_debugging"
    LOGIC = "logical_reasoning"
    CODE = "code_generation"


_CATEGORY_ALIASES: Mapping[str, KernelCategory] = MappingProxyType(
    {
        "factual": KernelCategory.FACTUAL,
        "math": KernelCategory.MATH,
        "sentiment": KernelCategory.SENTIMENT,
        "summary": KernelCategory.SUMMARY,
        "ner": KernelCategory.NER,
        "debug": KernelCategory.DEBUG,
        "logic": KernelCategory.LOGIC,
        "code": KernelCategory.CODE,
    }
)


# Keys are intentionally short because these schemas are being measured as a
# token-saving experiment.  The instruction remains explicit enough that a
# fixed remote model does not have to infer an alien language.
_KERNEL_INSTRUCTIONS: Mapping[KernelCategory, str] = MappingProxyType(
    {
        KernelCategory.FACTUAL:
            'value={"f":[complete fact clauses],"r":"required relationship/explanation"}',
        KernelCategory.MATH:
            'value={"a":"final answer with units","w":"compact calculation"}',
        KernelCategory.SENTIMENT:
            'value={"l":"label","p":[positive evidence],"n":[negative evidence]}',
        KernelCategory.SUMMARY:
            'value={"a":"final summary already satisfying every requested constraint"}',
        KernelCategory.NER:
            'value={"e":[["PERSON|ORGANIZATION|LOCATION|DATE","exact span"],...]}',
        KernelCategory.DEBUG:
            'value={"b":"exact buggy code","a":"complete corrected Python source","x":"brief fix"}',
        KernelCategory.LOGIC:
            'value={"a":"direct answer","v":[["variable","value"],...]}',
        KernelCategory.CODE:
            'value={"c":"complete requested code"}',
    }
)


@dataclass(frozen=True, slots=True)
class ProtocolPrompt:
    """A provider-neutral chat request plus its parsing contract."""

    messages: tuple[Mapping[str, str], ...]
    expected_task_ids: tuple[str, ...]
    max_tokens: int
    category: KernelCategory | None = None
    response_format: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class KernelAnswer:
    """One validated answer-kernel payload."""

    task_id: str
    category: KernelCategory
    payload: Mapping[str, Any]


def coerce_category(value: KernelCategory | str) -> KernelCategory:
    """Accept canonical category values and a small set of readable aliases."""

    if isinstance(value, KernelCategory):
        return value
    if not isinstance(value, str):
        raise ProtocolError("kernel category must be a string")
    try:
        return KernelCategory(value)
    except ValueError:
        try:
            return _CATEGORY_ALIASES[value]
        except KeyError as exc:
            raise ProtocolError(f"unsupported kernel category: {value!r}") from exc


def _validated_tasks(tasks: Sequence[Task]) -> tuple[Task, ...]:
    if isinstance(tasks, (str, bytes, bytearray)) or not isinstance(tasks, Sequence):
        raise ProtocolError("tasks must be a sequence")
    if not tasks:
        raise ProtocolError("at least one task is required")

    checked: list[Task] = []
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, Task):
            raise ProtocolError(f"tasks[{index}] must be a Task")
        if not task.task_id or not task.task_id.strip():
            raise ProtocolError(f"tasks[{index}].task_id must be non-empty")
        if task.task_id in seen:
            raise ProtocolError(f"duplicate task ID: {task.task_id}")
        if not isinstance(task.prompt, str) or not task.prompt.strip():
            raise ProtocolError(f"tasks[{index}].prompt must be non-empty")
        seen.add(task.task_id)
        checked.append(task)
    return tuple(checked)


def _validate_max_tokens(max_tokens: int) -> int:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ProtocolError("max_tokens must be an integer")
    if not 1 <= max_tokens <= 8192:
        raise ProtocolError("max_tokens must be between 1 and 8192")
    return max_tokens


def _copy_response_format(
    response_format: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if response_format is None:
        return None
    if not isinstance(response_format, Mapping) or not response_format:
        raise ProtocolError("response_format must be a non-empty mapping")
    # Round-tripping creates an isolated JSON-compatible value.  It prevents a
    # caller from mutating the schema while a request is in flight.
    try:
        copied = json.loads(
            json.dumps(response_format, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ProtocolError("response_format must be JSON-serializable") from exc
    if not isinstance(copied, dict):
        raise ProtocolError("response_format must encode a JSON object")
    return copied


def _task_object(tasks: Sequence[Task]) -> str:
    # JSON escaping is a reversible transport encoding, not prompt
    # compression. json.loads(user_content[2:]) recovers every prompt exactly,
    # including leading/trailing whitespace, newlines, code, and Unicode.
    payload = {task.task_id: task.prompt for task in tasks}
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def build_compact_natural_batch(
    tasks: Sequence[Task],
    *,
    max_tokens: int = 1024,
    response_format: Mapping[str, Any] | None = None,
) -> ProtocolPrompt:
    """Build a compact batch asking for final, judge-visible answers."""

    checked = _validated_tasks(tasks)
    system = (
        "Solve every task. Return only one JSON object mapping each exact task ID "
        "to its complete final answer. Obey each task's requested format."
    )
    return ProtocolPrompt(
        messages=(
            MappingProxyType({"role": "system", "content": system}),
            MappingProxyType({"role": "user", "content": "T=" + _task_object(checked)}),
        ),
        expected_task_ids=tuple(task.task_id for task in checked),
        max_tokens=_validate_max_tokens(max_tokens),
        response_format=_copy_response_format(response_format),
    )


def build_indexed_natural_batch(
    tasks: Sequence[Task],
    *,
    max_tokens: int = 1024,
    response_format: Mapping[str, Any] | None = None,
) -> ProtocolPrompt:
    """Build a lower-overhead ordered-array request.

    Task IDs never leave the process.  The array position is a lossless local
    index, which avoids paying to repeat arbitrary IDs in both directions.
    """

    checked = _validated_tasks(tasks)
    prompts = json.dumps(
        [task.prompt for task in checked],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return ProtocolPrompt(
        messages=(
            MappingProxyType(
                {
                    "role": "system",
                    "content": (
                        "Solve T in order. Return only a JSON array of complete final "
                        "answer strings; obey every requested format. For NER, emit one "
                        "TYPE: entity pair per entity; never group entities. Museums, "
                        "galleries, companies, labs, universities, and named forums are "
                        "ORGANIZATION, not LOCATION. For sentiment, put the label and reason in one "
                        "sentence as Label — reason, explicitly mentioning every stated "
                        "positive and negative aspect. Summaries must cover every explicitly "
                        "requested side or topic. In bullet summaries, never waste a bullet "
                        "on generic background; when present, cover benefits, challenges, "
                        "and responses separately."
                    ),
                }
            ),
            MappingProxyType({"role": "user", "content": "T=" + prompts}),
        ),
        expected_task_ids=tuple(task.task_id for task in checked),
        max_tokens=_validate_max_tokens(max_tokens),
        response_format=_copy_response_format(response_format),
    )


def build_typed_kernel_batch(
    tasks: Sequence[Task],
    category: KernelCategory | str,
    *,
    max_tokens: int = 768,
    response_format: Mapping[str, Any] | None = None,
) -> ProtocolPrompt:
    """Build one same-category request for compact, typed answer kernels."""

    checked = _validated_tasks(tasks)
    kind = coerce_category(category)
    system = (
        "Solve every task. Return only one JSON object mapping each exact task ID "
        f"to this {kind.value} kernel: {_KERNEL_INSTRUCTIONS[kind]}. "
        "Include all information required by the task; no text outside the object."
    )
    return ProtocolPrompt(
        messages=(
            MappingProxyType({"role": "system", "content": system}),
            MappingProxyType({"role": "user", "content": "T=" + _task_object(checked)}),
        ),
        expected_task_ids=tuple(task.task_id for task in checked),
        max_tokens=_validate_max_tokens(max_tokens),
        category=kind,
        response_format=_copy_response_format(response_format),
    )


def _strip_single_code_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 3 or lines[-1].strip() != "```":
        raise ProtocolError("response contains an incomplete code fence")
    opener = lines[0].strip().lower()
    if opener not in {"```", "```json"}:
        raise ProtocolError("response code fence must contain JSON")
    return "\n".join(lines[1:-1]).strip()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate response task ID: {key}")
        result[key] = value
    return result


def _decode_response_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("response content must be a non-empty string")
    candidate = _strip_single_code_fence(text)
    try:
        value = json.loads(candidate, object_pairs_hook=_unique_object)
    except ProtocolError:
        raise
    except json.JSONDecodeError as exc:
        raise ProtocolError(
            f"response is not valid JSON at line {exc.lineno}, column {exc.colno}"
        ) from exc
    if not isinstance(value, dict):
        raise ProtocolError("response root must be a JSON object")
    return value


def _validate_exact_ids(
    payload: Mapping[str, Any], expected_task_ids: Sequence[str]
) -> None:
    if isinstance(expected_task_ids, (str, bytes, bytearray)) or not isinstance(
        expected_task_ids, Sequence
    ):
        raise ProtocolError("expected task IDs must be a sequence")
    expected = tuple(expected_task_ids)
    if (
        not expected
        or any(not isinstance(item, str) or not item for item in expected)
        or len(expected) != len(set(expected))
    ):
        raise ProtocolError("expected task IDs must be non-empty unique strings")
    actual = set(payload)
    wanted = set(expected)
    missing = sorted(wanted - actual)
    unexpected = sorted(actual - wanted)
    if missing or unexpected:
        raise ProtocolError(
            f"response task IDs mismatch: missing={missing}, unexpected={unexpected}"
        )


def parse_natural_answers(
    text: str, expected_task_ids: Sequence[str]
) -> tuple[Result, ...]:
    """Parse a compact answer map, rejecting omissions and ID ambiguity."""

    payload = _decode_response_object(text)
    _validate_exact_ids(payload, expected_task_ids)
    results: list[Result] = []
    for task_id in expected_task_ids:
        answer = payload[task_id]
        if not isinstance(answer, str) or not answer.strip():
            raise ProtocolError(f"answer for task {task_id!r} must be a non-empty string")
        results.append(Result(task_id=task_id, answer=answer))
    return tuple(results)


def parse_indexed_natural_answers(
    text: str, expected_task_ids: Sequence[str]
) -> tuple[Result, ...]:
    """Parse an answer array and restore exact local task IDs by position."""

    expected = tuple(expected_task_ids)
    if not expected or len(expected) != len(set(expected)):
        raise ProtocolError("expected task IDs must be non-empty and unique")
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("response content must be a non-empty string")
    stripped = text.strip()
    try:
        candidate = _strip_single_code_fence(text)
    except ProtocolError:
        # With exactly one task, some otherwise-correct models return the
        # requested Python fence directly instead of wrapping it in a JSON
        # array. Position is still unambiguous, so accept only one complete,
        # non-JSON code fence. Multi-task batches remain strictly structured.
        lines = stripped.splitlines()
        if (
            len(expected) == 1
            and len(lines) >= 3
            and lines[0].strip().casefold() in {"```python", "```py"}
            and lines[-1].strip() == "```"
            and "\n".join(lines[1:-1]).strip()
        ):
            return (Result(expected[0], stripped),)
        raise
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        # A one-task plain-text response is also positionally lossless. Reject
        # anything that resembles malformed JSON or an incomplete fence.
        if (
            len(expected) == 1
            and not stripped.startswith(("[", "{", "```"))
        ):
            return (Result(expected[0], stripped),)
        raise ProtocolError(
            f"response is not valid JSON at line {exc.lineno}, column {exc.colno}"
        ) from exc
    if len(expected) == 1 and isinstance(payload, str) and payload.strip():
        return (Result(expected[0], payload),)
    if not isinstance(payload, list):
        raise ProtocolError("indexed response root must be a JSON array")
    if len(payload) != len(expected):
        raise ProtocolError(
            f"indexed response length mismatch: expected={len(expected)}, received={len(payload)}"
        )
    results: list[Result] = []
    for index, (task_id, answer) in enumerate(zip(expected, payload, strict=True)):
        if not isinstance(answer, str) or not answer.strip():
            raise ProtocolError(f"indexed answer {index} must be a non-empty string")
        results.append(Result(task_id, answer))
    return tuple(results)


def _string(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ProtocolError(f"kernel field {field!r} must be a non-empty string")
    return value


def _string_list(value: Any, field: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        raise ProtocolError(f"kernel field {field!r} must be a non-empty string list")
    return [_string(item, field) for item in value]


def _exact_fields(payload: Any, expected: set[str]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ProtocolError("answer kernel must be a JSON object")
    actual = set(payload)
    if actual != expected:
        raise ProtocolError(
            f"answer kernel fields mismatch: expected={sorted(expected)}, "
            f"received={sorted(actual)}"
        )
    return payload


def _pair_list(value: Any, field: str, allowed_first: set[str] | None = None) -> None:
    if not isinstance(value, list):
        raise ProtocolError(f"kernel field {field!r} must be a list")
    for index, pair in enumerate(value):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ProtocolError(f"kernel field {field!r}[{index}] must be a pair")
        first = _string(pair[0], f"{field}[{index}][0]")
        _string(pair[1], f"{field}[{index}][1]")
        if allowed_first is not None and first not in allowed_first:
            raise ProtocolError(f"unsupported entity type: {first!r}")


def _validate_kernel(category: KernelCategory, value: Any) -> Mapping[str, Any]:
    if category is KernelCategory.FACTUAL:
        item = _exact_fields(value, {"f", "r"})
        _string_list(item["f"], "f")
        _string(item["r"], "r", allow_empty=True)
    elif category is KernelCategory.MATH:
        item = _exact_fields(value, {"a", "w"})
        _string(item["a"], "a")
        _string(item["w"], "w")
    elif category is KernelCategory.SENTIMENT:
        item = _exact_fields(value, {"l", "p", "n"})
        label = _string(item["l"], "l")
        if label not in {"Positive", "Negative", "Neutral", "Mixed"}:
            raise ProtocolError(f"unsupported sentiment label: {label!r}")
        _string_list(item["p"], "p", allow_empty=True)
        _string_list(item["n"], "n", allow_empty=True)
    elif category is KernelCategory.SUMMARY:
        item = _exact_fields(value, {"a"})
        _string(item["a"], "a")
    elif category is KernelCategory.NER:
        item = _exact_fields(value, {"e"})
        _pair_list(
            item["e"],
            "e",
            {"PERSON", "ORGANIZATION", "LOCATION", "DATE"},
        )
    elif category is KernelCategory.DEBUG:
        item = _exact_fields(value, {"b", "a", "x"})
        _string(item["b"], "b")
        _string(item["a"], "a")
        _string(item["x"], "x")
    elif category is KernelCategory.LOGIC:
        item = _exact_fields(value, {"a", "v"})
        _string(item["a"], "a")
        _pair_list(item["v"], "v")
    else:
        item = _exact_fields(value, {"c"})
        _string(item["c"], "c")
    return item


def parse_kernel_answers(
    text: str,
    expected_task_ids: Sequence[str],
    category: KernelCategory | str,
) -> tuple[KernelAnswer, ...]:
    """Parse and type-check every kernel while preserving input task order."""

    kind = coerce_category(category)
    payload = _decode_response_object(text)
    _validate_exact_ids(payload, expected_task_ids)
    answers: list[KernelAnswer] = []
    for task_id in expected_task_ids:
        checked = _validate_kernel(kind, payload[task_id])
        answers.append(
            KernelAnswer(
                task_id=task_id,
                category=kind,
                payload=MappingProxyType(checked.copy()),
            )
        )
    return tuple(answers)


__all__ = [
    "KernelAnswer",
    "KernelCategory",
    "ProtocolError",
    "ProtocolPrompt",
    "build_compact_natural_batch",
    "build_indexed_natural_batch",
    "build_typed_kernel_batch",
    "coerce_category",
    "parse_kernel_answers",
    "parse_indexed_natural_answers",
    "parse_natural_answers",
]

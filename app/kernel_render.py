"""Fail-closed rendering for compact typed answer kernels.

The remote kernel protocol deliberately carries semantics rather than polished
prose.  This module is the only place where those kernels become judge-visible
answers.  Rendering is deterministic and lossless: it adds fixed connective
text, but never invents a fact, entity, unit, classification, assignment, or
piece of code.

Malformed kernels raise :class:`KernelRenderError`.  Callers should then use a
direct natural-answer path; silently repairing an ambiguous payload could turn
a token-saving experiment into an accuracy regression.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from .contracts import extract_answer_contract
from .io import Result, Task
from .protocols import KernelAnswer, KernelCategory, ProtocolError, coerce_category
from .renderers import render_logic_assignments, render_ner, render_sentiment
from .validators import ValidationStatus, count_words, validate_answer


class KernelRenderError(ValueError):
    """A kernel cannot be rendered without ambiguity or information loss."""


_SENTIMENT_LABELS = frozenset(("Positive", "Negative", "Neutral", "Mixed"))
_ENTITY_TYPES = frozenset(("PERSON", "ORGANIZATION", "LOCATION", "DATE"))
_MAX_EXPLANATION_WORDS = 80


def _mapping(payload: object, fields: set[str]) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise KernelRenderError("kernel payload must be a mapping")
    if any(not isinstance(key, str) for key in payload):
        raise KernelRenderError("kernel field names must be strings")
    actual = set(payload)
    if actual != fields:
        raise KernelRenderError(
            f"kernel fields mismatch: expected={sorted(fields)}, received={sorted(actual)}"
        )
    return payload


def _safe_text(
    value: object,
    field: str,
    *,
    multiline: bool = False,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise KernelRenderError(f"kernel field {field!r} must be a string")
    if not allow_empty and not value.strip():
        raise KernelRenderError(f"kernel field {field!r} must be non-empty")
    if value != value.strip():
        raise KernelRenderError(
            f"kernel field {field!r} must not have surrounding whitespace"
        )
    for character in value:
        codepoint = ord(character)
        if character == "\r" or codepoint == 0x7F:
            raise KernelRenderError(f"kernel field {field!r} contains unsafe controls")
        if codepoint < 0x20 and character not in ({"\n", "\t"} if multiline else set()):
            raise KernelRenderError(f"kernel field {field!r} contains unsafe controls")
        if not multiline and character in "\n\t":
            raise KernelRenderError(f"kernel field {field!r} must be a single line")
    return value


def _list(value: object, field: str, *, allow_empty: bool = False) -> list[Any]:
    if not isinstance(value, list):
        raise KernelRenderError(f"kernel field {field!r} must be a list")
    if not allow_empty and not value:
        raise KernelRenderError(f"kernel field {field!r} must not be empty")
    return value


def _string_list(value: object, field: str, *, allow_empty: bool = False) -> list[str]:
    return [
        _safe_text(item, f"{field}[{index}]")
        for index, item in enumerate(_list(value, field, allow_empty=allow_empty))
    ]


def _terminate(fragment: str) -> str:
    return fragment if fragment.endswith((".", "!", "?")) else fragment + "."


def _render_factual(payload: object) -> str:
    item = _mapping(payload, {"f", "r"})
    facts = _string_list(item["f"], "f")
    relation = _safe_text(item["r"], "r", allow_empty=True)
    # Every supplied clause remains an exact substring of the final answer.
    clauses = [*facts, *([relation] if relation else [])]
    return " ".join(_terminate(clause) for clause in clauses)


def _render_math(payload: object) -> str:
    item = _mapping(payload, {"a", "w"})
    final = _safe_text(item["a"], "a")
    work = _safe_text(item["w"], "w")
    # Do not parse or normalize the declared result: units and rounding are
    # semantic information owned by the model/solver, not this renderer.
    return f"{_terminate(final)} Work: {_terminate(work)}"


def _render_sentiment(payload: object) -> str:
    item = _mapping(payload, {"l", "p", "n"})
    label = _safe_text(item["l"], "l")
    if label not in _SENTIMENT_LABELS:
        raise KernelRenderError(f"unsupported sentiment label: {label!r}")
    positive = _string_list(item["p"], "p", allow_empty=True)
    negative = _string_list(item["n"], "n", allow_empty=True)

    if not positive and not negative:
        raise KernelRenderError("sentiment kernel must include evidence")
    if label == "Positive" and not positive:
        raise KernelRenderError("Positive sentiment requires positive evidence")
    if label == "Negative" and not negative:
        raise KernelRenderError("Negative sentiment requires negative evidence")
    if label == "Mixed" and (not positive or not negative):
        raise KernelRenderError("Mixed sentiment requires both evidence polarities")

    try:
        return render_sentiment(label, positive=positive, negative=negative)
    except (TypeError, ValueError) as exc:
        raise KernelRenderError(f"sentiment evidence is not safely renderable: {exc}") from exc


def _render_summary(payload: object) -> str:
    item = _mapping(payload, {"a"})
    # The kernel explicitly promises a final contract-satisfying answer.  Any
    # rewriting here could break exact sentence, bullet, or word constraints.
    return _safe_text(item["a"], "a", multiline=True)


def _pairs(value: object, field: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for index, raw in enumerate(_list(value, field, allow_empty=True)):
        if not isinstance(raw, list) or len(raw) != 2:
            raise KernelRenderError(f"kernel field {field!r}[{index}] must be a pair")
        first = _safe_text(raw[0], f"{field}[{index}][0]")
        second = _safe_text(raw[1], f"{field}[{index}][1]")
        pairs.append((first, second))
    return pairs


def _render_ner(payload: object) -> str:
    item = _mapping(payload, {"e"})
    pairs = _pairs(item["e"], "e")
    if not pairs:
        return "No named entities."
    typed: list[tuple[str, str]] = []
    for index, (entity_type, span) in enumerate(pairs):
        if entity_type not in _ENTITY_TYPES:
            raise KernelRenderError(
                f"unsupported entity type at e[{index}]: {entity_type!r}"
            )
        typed.append((span, entity_type))
    try:
        return render_ner(typed)
    except (TypeError, ValueError) as exc:
        raise KernelRenderError(f"entity spans are not safely renderable: {exc}") from exc


def _complete_python(source: object, field: str) -> str:
    code = _safe_text(source, field, multiline=True)
    if "```" in code:
        raise KernelRenderError(f"kernel field {field!r} must contain raw code, not a fence")
    try:
        compile(code, "<kernel>", "exec")
    except (SyntaxError, ValueError, TypeError) as exc:
        raise KernelRenderError(
            f"kernel field {field!r} is not complete executable Python: {exc}"
        ) from exc
    return code


def _render_debug(payload: object) -> str:
    item = _mapping(payload, {"b", "a", "x"})
    buggy = _safe_text(item["b"], "b", multiline=True)
    corrected = _complete_python(item["a"], "a")
    explanation = _safe_text(item["x"], "x")
    if buggy == corrected:
        raise KernelRenderError("debug kernel does not change the buggy code")
    if count_words(explanation) > _MAX_EXPLANATION_WORDS:
        raise KernelRenderError("debug explanation is not concise")
    return f"{_terminate(explanation)}\n\n```python\n{corrected}\n```"


def _explicit_assignment_in_answer(answer: str, key: str, value: str) -> bool:
    """Recognize only unambiguously affirmative assignment phrasings."""

    key_pattern = re.escape(key)
    value_pattern = re.escape(value)
    symbolic = r"\s*(?:=|:)\s*"
    verbal = r"\s+(?:is|has|owns|gets|uses|matches|corresponds\s+to)\s+(?:the\s+)?"
    pattern = (
        rf"(?<!\w){key_pattern}(?!\w)(?:{symbolic}|{verbal})"
        rf"(?<!\w){value_pattern}(?!\w)"
    )
    return bool(re.search(pattern, answer, flags=re.IGNORECASE))


def _render_logic(payload: object) -> str:
    item = _mapping(payload, {"a", "v"})
    direct = _safe_text(item["a"], "a")
    assignments = _pairs(item["v"], "v")

    # Duplicate variables are ambiguous even when their values happen to
    # match.  render_logic_assignments enforces that invariant for retained
    # pairs; enforce it before filtering too so duplicates cannot disappear.
    normalized_keys: set[str] = set()
    for key, _ in assignments:
        normalized = key.casefold()
        if normalized in normalized_keys:
            raise KernelRenderError(f"duplicate logic assignment key: {key}")
        normalized_keys.add(normalized)

    remaining = [
        pair
        for pair in assignments
        if not _explicit_assignment_in_answer(direct, pair[0], pair[1])
    ]
    visible = _terminate(direct)
    if not remaining:
        return visible
    try:
        rendered = render_logic_assignments(remaining)
    except (TypeError, ValueError) as exc:
        raise KernelRenderError(f"logic assignments are not safely renderable: {exc}") from exc
    return f"{visible} Assignments: {rendered}"


def _render_code(payload: object) -> str:
    item = _mapping(payload, {"c"})
    # Raw code is already the most precise judge-visible form.  Adding prose or
    # a Markdown fence can violate an explicit code-only contract.
    return _complete_python(item["c"], "c")


_RENDERERS = {
    KernelCategory.FACTUAL: _render_factual,
    KernelCategory.MATH: _render_math,
    KernelCategory.SENTIMENT: _render_sentiment,
    KernelCategory.SUMMARY: _render_summary,
    KernelCategory.NER: _render_ner,
    KernelCategory.DEBUG: _render_debug,
    KernelCategory.LOGIC: _render_logic,
    KernelCategory.CODE: _render_code,
}


def _surface_validate(result: Result, task: Task) -> None:
    if not isinstance(task, Task):
        raise KernelRenderError("surface validation requires a Task")
    if task.task_id != result.task_id:
        raise KernelRenderError(
            f"kernel/task ID mismatch: {result.task_id!r} != {task.task_id!r}"
        )
    try:
        contract = extract_answer_contract(task.prompt)
        report = validate_answer(result.answer, contract)
    except (TypeError, ValueError) as exc:
        raise KernelRenderError(f"surface contract could not be checked: {exc}") from exc
    if report.status is ValidationStatus.FAIL:
        failures = ", ".join(check.name for check in report.failures)
        raise KernelRenderError(
            f"rendered answer violates task {task.task_id!r} surface contract: {failures}"
        )


def render_kernel_answer(
    kernel: KernelAnswer,
    *,
    task: Task | None = None,
) -> Result:
    """Render one typed kernel into a complete judge-visible result.

    When ``task`` is supplied, every understood surface contract is checked.
    Indeterminate contracts are allowed only when all understood checks pass;
    a deterministic violation always raises ``KernelRenderError``.
    """

    if not isinstance(kernel, KernelAnswer):
        raise KernelRenderError("kernel must be a KernelAnswer")
    task_id = _safe_text(kernel.task_id, "task_id")
    try:
        category = coerce_category(kernel.category)
    except ProtocolError as exc:
        raise KernelRenderError(str(exc)) from exc
    answer = _RENDERERS[category](kernel.payload)
    if not answer.strip():  # Defensive invariant for future renderer changes.
        raise KernelRenderError("renderer produced an empty answer")
    result = Result(task_id=task_id, answer=answer)
    if task is not None:
        _surface_validate(result, task)
    return result


def render_kernel_answers(
    kernels: Sequence[KernelAnswer],
    *,
    tasks: Sequence[Task] | None = None,
) -> tuple[Result, ...]:
    """Render a batch atomically while preserving kernel ID order.

    The optional tasks may be in any order; they are matched by exact ID.
    Duplicate, missing, or unexpected IDs are rejected before rendering.
    """

    if isinstance(kernels, (str, bytes, bytearray)) or not isinstance(kernels, Sequence):
        raise KernelRenderError("kernels must be a sequence")
    if not kernels:
        raise KernelRenderError("at least one kernel is required")
    kernel_ids: list[str] = []
    for index, kernel in enumerate(kernels):
        if not isinstance(kernel, KernelAnswer):
            raise KernelRenderError(f"kernels[{index}] must be a KernelAnswer")
        kernel_ids.append(_safe_text(kernel.task_id, f"kernels[{index}].task_id"))
    if len(kernel_ids) != len(set(kernel_ids)):
        raise KernelRenderError("kernel task IDs must be unique")

    task_by_id: dict[str, Task] | None = None
    if tasks is not None:
        if isinstance(tasks, (str, bytes, bytearray)) or not isinstance(tasks, Sequence):
            raise KernelRenderError("tasks must be a sequence")
        task_by_id = {}
        for index, task in enumerate(tasks):
            if not isinstance(task, Task):
                raise KernelRenderError(f"tasks[{index}] must be a Task")
            if task.task_id in task_by_id:
                raise KernelRenderError(f"duplicate task ID: {task.task_id}")
            task_by_id[task.task_id] = task
        missing = sorted(set(kernel_ids) - set(task_by_id))
        unexpected = sorted(set(task_by_id) - set(kernel_ids))
        if missing or unexpected:
            raise KernelRenderError(
                f"kernel/task IDs mismatch: missing_tasks={missing}, "
                f"unexpected_tasks={unexpected}"
            )

    return tuple(
        render_kernel_answer(
            kernel,
            task=None if task_by_id is None else task_by_id[kernel.task_id],
        )
        for kernel in kernels
    )


# Singular/plural names read naturally at call sites; the alias also makes the
# batch operation easy to discover without maintaining a second code path.
render_kernel_batch = render_kernel_answers


__all__ = [
    "KernelRenderError",
    "render_kernel_answer",
    "render_kernel_answers",
    "render_kernel_batch",
]

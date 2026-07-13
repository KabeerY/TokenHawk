"""Conservative repair for omitted suffix-marked organizations in NER answers.

This module does not attempt general named-entity recognition. It covers one
high-precision shape that models occasionally omit: a title-cased name ending
in a conventional organization suffix. Ambiguous prompts are deliberately left
unchanged.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

from .classify import Category, classify_prompt
from .io import Result, Task


_ORGANIZATION_SUFFIXES = frozenset(
    {
        "Agency",
        "Association",
        "Bank",
        "Company",
        "Conference",
        "Corp",
        "Corporation",
        "Council",
        "FC",
        "Forum",
        "Foundation",
        "Inc",
        "Institute",
        "Laboratory",
        "Labs",
        "Ltd",
        "Summit",
        "United",
        "University",
    }
)
_LEADING_NON_NAME_WORDS = frozenset(
    {"A", "An", "At", "During", "From", "In", "Join", "On", "The", "To"}
)
_WORD_RE = re.compile(r"[^\W_]+(?:[&'’.-][^\W_]+)*", flags=re.UNICODE)
_LABELED_ENTITY_LINE_RE = re.compile(
    r"^\s*(?:PERSON|ORGANIZATION|LOCATION|DATE)\s*:\s*\S.*$",
    flags=re.IGNORECASE,
)


def _is_title_token(token: str) -> bool:
    first_letter = next((character for character in token if character.isalpha()), "")
    return bool(first_letter and first_letter.isupper())


def _named_organization_candidates(prompt: str) -> tuple[str, ...]:
    words = tuple(_WORD_RE.finditer(prompt))
    candidates: list[str] = []

    for suffix_index, suffix_match in enumerate(words):
        if suffix_match.group(0) not in _ORGANIZATION_SUFFIXES:
            continue

        start_index = suffix_index
        while start_index > 0:
            previous = words[start_index - 1]
            current = words[start_index]
            separator = prompt[previous.end() : current.start()]
            # Punctuation and line boundaries are conservative name boundaries.
            if not separator or not separator.isspace() or "\n" in separator:
                break
            if not _is_title_token(previous.group(0)):
                break
            start_index -= 1

        while (
            start_index < suffix_index
            and words[start_index].group(0) in _LEADING_NON_NAME_WORDS
        ):
            start_index += 1

        # A bare capitalized "Forum" is insufficient evidence of a named org.
        if start_index == suffix_index:
            continue

        candidate = prompt[words[start_index].start() : suffix_match.end()]
        if candidate not in candidates:
            candidates.append(candidate)

    return tuple(candidates)


def repair_remote_ner_answer(task: Task, result: Result) -> Result:
    """Append one unambiguous omitted event name as an organization.

    Existing answer text is retained byte-for-byte as a prefix. We do not
    relabel an already-mentioned phrase, guess among multiple distinct event
    names, or modify a task that was not explicitly classified as NER.
    """

    if result.task_id != task.task_id:
        return result
    if classify_prompt(task.prompt).category is not Category.NER:
        return result
    if not result.answer.strip():
        return result

    lines = result.answer.splitlines()
    seen_lines: set[str] = set()
    deduplicated: list[str] = []
    for line in lines:
        identity = " ".join(line.split()).casefold()
        if _LABELED_ENTITY_LINE_RE.fullmatch(line) and identity in seen_lines:
            continue
        if _LABELED_ENTITY_LINE_RE.fullmatch(line):
            seen_lines.add(identity)
        deduplicated.append(line)
    if len(deduplicated) != len(lines):
        result = Result(result.task_id, "\n".join(deduplicated))

    candidates = _named_organization_candidates(task.prompt)
    if len(candidates) != 1:
        return result
    candidate = candidates[0]

    normalized_answer = " ".join(result.answer.split()).casefold()
    normalized_candidate = " ".join(candidate.split()).casefold()
    if normalized_candidate in normalized_answer:
        return result

    if "\n" in result.answer:
        separator = "" if result.answer.endswith("\n") else "\n"
    elif result.answer[-1].isspace() or result.answer.endswith(";"):
        separator = "" if result.answer[-1].isspace() else " "
    else:
        separator = "; "
    return Result(
        result.task_id,
        result.answer + separator + f"ORGANIZATION: {candidate}",
    )


def repair_remote_ner_results(
    tasks: Sequence[Task], results: Sequence[Result]
) -> tuple[Result, ...]:
    """Apply the narrow repair after remote results regain original task IDs."""

    tasks_by_id: Mapping[str, Task] = {task.task_id: task for task in tasks}
    repaired: list[Result] = []
    for result in results:
        task = tasks_by_id.get(result.task_id)
        repaired.append(
            result if task is None else repair_remote_ner_answer(task, result)
        )
    return tuple(repaired)


__all__ = ["repair_remote_ner_answer", "repair_remote_ner_results"]

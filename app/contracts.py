"""Conservative extraction of explicit, mechanically checkable answer contracts.

This module intentionally understands only a small grammar.  It is safer to
surface an unsupported or contradictory instruction than to silently turn it
into a requirement the prompt did not state.  Semantic requirements (for
example, which ideas a summary must cover) belong to the task solver/rubric,
not to this surface-contract parser.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Iterable, Literal


class ContractIssueKind(str, Enum):
    """Why a contract could not be made fully machine-checkable."""

    UNKNOWN = "unknown"
    CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class ContractIssue:
    kind: ContractIssueKind
    field: str
    detail: str


WordLimitKind = Literal["exact", "maximum"]
WordLimitScope = Literal["answer", "bullet", "numbered_item", "unknown_item"]


@dataclass(frozen=True, slots=True)
class WordLimit:
    kind: WordLimitKind
    count: int
    scope: WordLimitScope = "answer"
    source: str = ""

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("word-limit count must be non-negative")


@dataclass(frozen=True, slots=True)
class AnswerContract:
    """The explicit subset of a prompt that can be checked mechanically."""

    sentence_count: int | None = None
    bullet_count: int | None = None
    numbered_item_count: int | None = None
    word_limits: tuple[WordLimit, ...] = ()
    allowed_labels: tuple[str, ...] = ()
    justification_sentence_count: int | None = None
    ner_types: tuple[str, ...] = ()
    python_function_name: str | None = None
    issues: tuple[ContractIssue, ...] = ()

    @property
    def is_fully_understood(self) -> bool:
        return not self.issues

    @property
    def has_conflicts(self) -> bool:
        return any(issue.kind is ContractIssueKind.CONFLICT for issue in self.issues)

    @property
    def has_constraints(self) -> bool:
        return any(
            (
                self.sentence_count is not None,
                self.bullet_count is not None,
                self.numbered_item_count is not None,
                bool(self.word_limits),
                bool(self.allowed_labels),
                self.justification_sentence_count is not None,
                bool(self.ner_types),
                self.python_function_name is not None,
            )
        )


_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
_NUMBER_PATTERN = r"(?:\d+|" + "|".join(_NUMBER_WORDS) + r")"


def _count(raw: str) -> int:
    lowered = raw.casefold()
    return _NUMBER_WORDS.get(lowered, int(raw) if raw.isdigit() else -1)


def _matches(patterns: Iterable[str], prompt: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, prompt, flags=re.IGNORECASE):
            found.append((_count(match.group("count")), match.group(0)))
    return found


def _resolve_count(
    field: str,
    matches: Iterable[tuple[int, str]],
    issues: list[ContractIssue],
) -> int | None:
    values = {value for value, _ in matches if value >= 0}
    if len(values) > 1:
        issues.append(
            ContractIssue(
                ContractIssueKind.CONFLICT,
                field,
                f"multiple explicit values were found: {sorted(values)}",
            )
        )
        return None
    return next(iter(values), None)


def _dedupe_preserving_order(values: Iterable[str]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return tuple(result)


def _extract_labels(prompt: str, issues: list[ContractIssue]) -> tuple[str, ...]:
    # Stop at the next instruction.  Deliberately do not treat arbitrary title
    # case words as labels; the prompt must explicitly use "classify ... as".
    pattern = re.compile(
        r"\bclassif(?:y|ication)\b[^\n:]{0,100}?\bas\s+"
        r"(?P<labels>[A-Za-z][A-Za-z ,_-]{0,100}?)"
        r"(?=\s+and\s+(?:give|provide|explain|justify)\b|\s*[:.;\n]|$)",
        flags=re.IGNORECASE,
    )
    sets: list[tuple[str, ...]] = []
    for match in pattern.finditer(prompt):
        raw = match.group("labels")
        canonical_list = re.sub(r",?\s+(?:or|and)\s+", ",", raw, flags=re.IGNORECASE)
        pieces = re.split(r"\s*,\s*", canonical_list)
        labels = tuple(piece.strip(" \t,.-") for piece in pieces if piece.strip(" \t,.-"))
        # A greedy surface match can absorb prose.  Reject rather than guess.
        if not labels or any(len(label.split()) > 3 for label in labels):
            issues.append(
                ContractIssue(
                    ContractIssueKind.UNKNOWN,
                    "allowed_labels",
                    f"could not safely parse explicit label list: {raw!r}",
                )
            )
            continue
        sets.append(_dedupe_preserving_order(labels))

    normalized_sets = {tuple(label.casefold() for label in labels) for labels in sets}
    if len(normalized_sets) > 1:
        issues.append(
            ContractIssue(
                ContractIssueKind.CONFLICT,
                "allowed_labels",
                "multiple different explicit label sets were found",
            )
        )
        return ()
    return sets[0] if sets else ()


def _extract_ner_types(prompt: str) -> tuple[str, ...]:
    if not re.search(r"\bnamed entit(?:y|ies)\b", prompt, flags=re.IGNORECASE):
        return ()
    if not re.search(r"\b(?:label|type|categor(?:y|ize))\b", prompt, flags=re.IGNORECASE):
        return ()
    known = ("PERSON", "ORGANIZATION", "ORGANISATION", "LOCATION", "DATE")
    occurrences: list[tuple[int, str]] = []
    for entity_type in known:
        match = re.search(rf"\b{entity_type}\b", prompt, flags=re.IGNORECASE)
        if match:
            normalized = "ORGANIZATION" if entity_type == "ORGANISATION" else entity_type
            occurrences.append((match.start(), normalized))
    return _dedupe_preserving_order(value for _, value in sorted(occurrences))


def _extract_function_name(prompt: str, issues: list[ContractIssue]) -> str | None:
    names: list[str] = []
    patterns = (
        r"\bdef\s+([A-Za-z_]\w*)\s*\(",
        r"\b(?:Python\s+)?function\s+(?:named\s+|called\s+)?([A-Za-z_]\w*)\s*\(",
        r"\b(?:Python\s+)?function\s+(?:named\s+|called\s+)([A-Za-z_]\w*)\b",
        r"\bfix\s+(?:the\s+function\s+)?([A-Za-z_]\w*)\s+so\b",
    )
    for pattern in patterns:
        names.extend(match.group(1) for match in re.finditer(pattern, prompt, re.IGNORECASE))
    unique = _dedupe_preserving_order(names)
    if len(unique) > 1:
        issues.append(
            ContractIssue(
                ContractIssueKind.CONFLICT,
                "python_function_name",
                f"multiple function names were found: {list(unique)}",
            )
        )
        return None
    if unique:
        return unique[0]
    if re.search(r"\b(?:write|create|implement|fix)\b[^.\n]{0,80}\bPython function\b", prompt, re.IGNORECASE):
        issues.append(
            ContractIssue(
                ContractIssueKind.UNKNOWN,
                "python_function_name",
                "a Python function was requested without an explicit parseable name",
            )
        )
    return None


def _word_limit_scope(
    prompt: str,
    start: int,
    end: int,
    bullet_count: int | None,
    numbered_count: int | None,
) -> WordLimitScope:
    nearby = prompt[max(0, start - 90) : min(len(prompt), end + 45)].casefold()
    per_item = bool(re.search(r"\beach\b", nearby))
    if not per_item:
        return "answer"
    if re.search(r"\bbullet(?: point)?s?\b", nearby):
        return "bullet"
    if re.search(r"\bnumbered (?:items?|points?)\b", nearby):
        return "numbered_item"
    return "unknown_item"


def _extract_word_limits(
    prompt: str,
    bullet_count: int | None,
    numbered_count: int | None,
    issues: list[ContractIssue],
) -> tuple[WordLimit, ...]:
    limits: list[WordLimit] = []
    patterns: tuple[tuple[WordLimitKind, str, int], ...] = (
        ("exact", rf"\b(?:each\s+)?(?:in\s+)?exactly\s+(?P<count>{_NUMBER_PATTERN})\s+words?\b", 0),
        ("maximum", rf"\b(?:each\s+)?(?:at most|no more than|no longer than|a maximum of|maximum of)\s+(?P<count>{_NUMBER_PATTERN})\s+words?\b", 0),
        # "Under N" and "fewer than N" are strict; their inclusive maximum
        # is N-1, which is a deterministic conversion rather than a guess.
        ("maximum", rf"\b(?:each\s+)?(?:under|fewer than|less than)\s+(?P<count>{_NUMBER_PATTERN})\s+words?\b", -1),
    )
    occupied: list[tuple[int, int]] = []
    for kind, pattern, adjustment in patterns:
        for match in re.finditer(pattern, prompt, flags=re.IGNORECASE):
            if any(match.start() < right and match.end() > left for left, right in occupied):
                continue
            occupied.append((match.start(), match.end()))
            value = _count(match.group("count")) + adjustment
            if value < 0:
                issues.append(
                    ContractIssue(
                        ContractIssueKind.UNKNOWN,
                        "word_limits",
                        f"invalid word limit: {match.group(0)!r}",
                    )
                )
                continue
            limits.append(
                WordLimit(
                    kind=kind,
                    count=value,
                    scope=_word_limit_scope(
                        prompt, match.start(), match.end(), bullet_count, numbered_count
                    ),
                    source=match.group(0),
                )
            )

    # Remove exact duplicates while retaining the source text of the first.
    unique: list[WordLimit] = []
    keys: set[tuple[str, int, str]] = set()
    for limit in sorted(limits, key=lambda item: prompt.casefold().find(item.source.casefold())):
        key = (limit.kind, limit.count, limit.scope)
        if key not in keys:
            keys.add(key)
            unique.append(limit)

    by_scope: dict[str, list[WordLimit]] = {}
    for limit in unique:
        by_scope.setdefault(limit.scope, []).append(limit)
    for scope, scoped in by_scope.items():
        exacts = {item.count for item in scoped if item.kind == "exact"}
        maxima = {item.count for item in scoped if item.kind == "maximum"}
        if len(exacts) > 1:
            issues.append(
                ContractIssue(
                    ContractIssueKind.CONFLICT,
                    "word_limits",
                    f"conflicting exact word counts for {scope}: {sorted(exacts)}",
                )
            )
        if exacts and maxima and next(iter(exacts)) > min(maxima):
            issues.append(
                ContractIssue(
                    ContractIssueKind.CONFLICT,
                    "word_limits",
                    f"exact word count exceeds maximum for {scope}",
                )
            )
    for limit in unique:
        if limit.scope == "unknown_item":
            issues.append(
                ContractIssue(
                    ContractIssueKind.UNKNOWN,
                    "word_limits",
                    f"could not determine the item type for {limit.source!r}",
                )
            )
    return tuple(unique)


def extract_answer_contract(prompt: str) -> AnswerContract:
    """Extract only explicit surface constraints from ``prompt``.

    Unsupported/vague constraints and contradictions are returned in
    ``AnswerContract.issues``.  Callers must not treat an issue-bearing
    contract as fully certified even when every understood check passes.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    issues: list[ContractIssue] = []
    # Most evaluation prompts delimit source material with a colon.  Surface
    # constraints found inside that source are content, not instructions.  A
    # function declaration is the sole exception and is parsed from the full
    # prompt below because debugging snippets normally follow the colon.
    instruction = prompt.split(":", 1)[0]

    sentence_matches = _matches(
        (
            rf"\bexactly\s+(?P<count>{_NUMBER_PATTERN})\s+sentences?\b",
            rf"\bin\s+(?P<count>{_NUMBER_PATTERN})\s+sentences?\b",
        ),
        instruction,
    )
    sentence_count = _resolve_count("sentence_count", sentence_matches, issues)

    bullet_matches = _matches(
        (
            rf"\b(?:in\s+|as\s+)?(?:exactly\s+)?(?P<count>{_NUMBER_PATTERN})\s+bullet points?\b",
        ),
        instruction,
    )
    bullet_count = _resolve_count("bullet_count", bullet_matches, issues)

    numbered_matches = _matches(
        (
            rf"\b(?:in\s+|as\s+)?(?:exactly\s+)?(?P<count>{_NUMBER_PATTERN})\s+numbered (?:items?|points?)\b",
        ),
        instruction,
    )
    numbered_count = _resolve_count("numbered_item_count", numbered_matches, issues)

    justification_matches = _matches(
        (
            rf"\b(?P<count>{_NUMBER_PATTERN})-sentence\s+(?:reason|justification|explanation)\b",
            rf"\b(?:reason|justification|explanation)\s+in\s+(?:exactly\s+)?(?P<count>{_NUMBER_PATTERN})\s+sentences?\b",
        ),
        instruction,
    )
    justification_count = _resolve_count(
        "justification_sentence_count", justification_matches, issues
    )

    if bullet_count is not None and numbered_count is not None:
        issues.append(
            ContractIssue(
                ContractIssueKind.CONFLICT,
                "list_style",
                "both bullet and numbered-item output styles were explicitly requested",
            )
        )

    allowed_labels = _extract_labels(instruction, issues)
    ner_types = _extract_ner_types(instruction)
    function_name = _extract_function_name(prompt, issues)
    word_limits = _extract_word_limits(
        instruction, bullet_count, numbered_count, issues
    )

    vague_patterns = (
        (r"\bbrief(?:ly)?\b", "vague_length", "briefness has no numeric limit"),
        (r"\bconcise(?:ly)?\b", "vague_length", "conciseness has no numeric limit"),
        (r"\b(?:a few|several)\s+(?:words|sentences|bullets?|items?)\b", "vague_count", "a vague count was requested"),
        (r"\b(?:at least|minimum of)\s+\w+\s+(?:words|sentences|bullets?|items?)\b", "unsupported_minimum", "minimum constraints are not handled by this parser"),
        (r"\b(?:between|from)\s+\w+\s+(?:and|to)\s+\w+\s+words\b", "unsupported_range", "word-count ranges are not handled by this parser"),
        (r"\b(?:return|respond|answer|output|format|provide|present)\b[^.\n:]{0,50}?\b(?:JSON|YAML|CSV|(?:markdown\s+)?table)\b", "unsupported_format", "an unsupported explicit output format was requested"),
        (rf"\b(?:exactly\s+)?(?P<count>{_NUMBER_PATTERN})\s+paragraphs?\b", "unsupported_paragraphs", "paragraph-count constraints are not handled by this parser"),
    )
    for pattern, field, detail in vague_patterns:
        if re.search(pattern, instruction, flags=re.IGNORECASE):
            issues.append(ContractIssue(ContractIssueKind.UNKNOWN, field, detail))

    # Stable de-duplication makes reports deterministic even when overlapping
    # conservative detectors surface the same limitation.
    unique_issues: list[ContractIssue] = []
    seen_issues: set[tuple[str, str, str]] = set()
    for issue in issues:
        key = (issue.kind.value, issue.field, issue.detail)
        if key not in seen_issues:
            seen_issues.add(key)
            unique_issues.append(issue)

    return AnswerContract(
        sentence_count=sentence_count,
        bullet_count=bullet_count,
        numbered_item_count=numbered_count,
        word_limits=word_limits,
        allowed_labels=allowed_labels,
        justification_sentence_count=justification_count,
        ner_types=ner_types,
        python_function_name=function_name,
        issues=tuple(unique_issues),
    )


__all__ = [
    "AnswerContract",
    "ContractIssue",
    "ContractIssueKind",
    "WordLimit",
    "extract_answer_contract",
]

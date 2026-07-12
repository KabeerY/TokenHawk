"""Deterministic surface validation for :mod:`app.contracts`.

These checks validate form, never semantic correctness.  A report can be
``PASS`` only for every understood surface requirement; a contract issue makes
the result ``INDETERMINATE`` even if the understood checks pass.  Any observed
violation is a deterministic ``FAIL``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
import re
from typing import Iterable

from .contracts import AnswerContract, ContractIssue, WordLimit


class ValidationStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    name: str
    status: ValidationStatus
    expected: str = ""
    actual: str = ""
    detail: str = ""

    @property
    def passed(self) -> bool | None:
        if self.status is ValidationStatus.PASS:
            return True
        if self.status is ValidationStatus.FAIL:
            return False
        return None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    status: ValidationStatus
    checks: tuple[ValidationCheck, ...]
    contract_issues: tuple[ContractIssue, ...] = ()

    @property
    def known_constraints_passed(self) -> bool:
        return all(check.status is not ValidationStatus.FAIL for check in self.checks)

    @property
    def fully_validated(self) -> bool:
        return self.status is ValidationStatus.PASS

    @property
    def failures(self) -> tuple[ValidationCheck, ...]:
        return tuple(check for check in self.checks if check.status is ValidationStatus.FAIL)


_WORD_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", flags=re.UNICODE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+?)\s*$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.+?)\s*$")


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def count_sentences(text: str) -> int:
    """Count surface sentences without splitting decimal points.

    This is deliberately a format counter, not a linguistic sentence parser.
    A non-empty fragment without terminal punctuation counts as one sentence,
    matching normal judge expectations for terse answers.
    """

    stripped = text.strip()
    if not stripped:
        return 0
    # Remove decimal points and common English abbreviations before counting
    # terminal marks.  Newline list items without punctuation remain fragments
    # and are handled as one sentence each only when there are no marks at all.
    protected = re.sub(r"(?<=\d)\.(?=\d)", "", stripped)
    protected = re.sub(
        r"\b(?:e\.g|i\.e|Mr|Mrs|Ms|Dr|Prof|vs|etc)\.",
        lambda match: match.group(0).replace(".", ""),
        protected,
        flags=re.IGNORECASE,
    )
    endings = re.findall(r"[.!?]+(?=(?:[\"'’”)]|\s|$))", protected)
    return len(endings) if endings else 1


def _check(name: str, passed: bool, expected: object, actual: object, detail: str = "") -> ValidationCheck:
    return ValidationCheck(
        name=name,
        status=ValidationStatus.PASS if passed else ValidationStatus.FAIL,
        expected=str(expected),
        actual=str(actual),
        detail=detail,
    )


def _nonempty_lines(answer: str) -> list[str]:
    return [line for line in answer.splitlines() if line.strip()]


def _list_items(answer: str, pattern: re.Pattern[str]) -> tuple[list[str], list[str]]:
    lines = _nonempty_lines(answer)
    items: list[str] = []
    unmatched: list[str] = []
    for line in lines:
        match = pattern.fullmatch(line)
        if match:
            items.append(match.group(1))
        else:
            unmatched.append(line)
    return items, unmatched


def _leading_label(answer: str, labels: Iterable[str]) -> str | None:
    for label in sorted(labels, key=len, reverse=True):
        match = re.match(rf"^\s*({re.escape(label)})(?=\s|[-—–:.)]|$)", answer, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _justification_text(answer: str, labels: tuple[str, ...]) -> str:
    if not labels:
        return answer.strip()
    for label in sorted(labels, key=len, reverse=True):
        match = re.match(
            rf"^\s*{re.escape(label)}\s*(?:[-—–:.)]+\s*)?(?P<reason>.*)$",
            answer,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group("reason").strip()
    return ""


def _word_limit_checks(
    answer: str,
    limits: tuple[WordLimit, ...],
    bullets: list[str],
    numbered: list[str],
) -> list[ValidationCheck]:
    checks: list[ValidationCheck] = []
    for index, limit in enumerate(limits):
        name = f"words:{limit.scope}:{limit.kind}:{index}"
        if limit.scope == "answer":
            counts = [count_words(answer)]
        elif limit.scope == "bullet":
            counts = [count_words(item) for item in bullets]
        elif limit.scope == "numbered_item":
            counts = [count_words(item) for item in numbered]
        else:
            checks.append(
                ValidationCheck(
                    name,
                    ValidationStatus.INDETERMINATE,
                    expected=f"{limit.kind} {limit.count} words",
                    detail="the contract did not identify which items receive this limit",
                )
            )
            continue

        if not counts:
            checks.append(
                _check(name, False, f"{limit.kind} {limit.count}", "no matching items")
            )
            continue
        if limit.kind == "exact":
            passed = all(count == limit.count for count in counts)
            expected = f"each count == {limit.count}"
        else:
            passed = all(count <= limit.count for count in counts)
            expected = f"each count <= {limit.count}"
        checks.append(_check(name, passed, expected, counts))
    return checks


def _strip_code_fence(answer: str) -> str:
    blocks = re.findall(
        r"```(?:python|py)?\s*\n?(.*?)\n?```",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if len(blocks) == 1:
        return blocks[0].strip()
    return answer.strip()


def _function_check(answer: str, expected_name: str) -> ValidationCheck:
    source = _strip_code_fence(answer)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return _check(
            "python:function_name",
            False,
            expected_name,
            "unparseable Python",
            f"syntax error: {exc.msg}",
        )
    names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return _check(
        "python:function_name",
        expected_name in names,
        expected_name,
        names,
        "checks only the declared top-level function name, not code behavior",
    )


def validate_answer(answer: str, contract: AnswerContract) -> ValidationReport:
    """Validate an answer against every understood surface constraint."""

    if not isinstance(answer, str):
        check = _check("answer:nonempty", False, "non-empty string", type(answer).__name__)
        return ValidationReport(ValidationStatus.FAIL, (check,), contract.issues)

    checks: list[ValidationCheck] = []
    checks.append(_check("answer:nonempty", bool(answer.strip()), "non-empty", bool(answer.strip())))
    if not answer.strip():
        return ValidationReport(ValidationStatus.FAIL, tuple(checks), contract.issues)

    bullets, non_bullets = _list_items(answer, _BULLET_RE)
    numbered, non_numbered = _list_items(answer, _NUMBERED_RE)

    if contract.sentence_count is not None:
        actual = count_sentences(answer)
        checks.append(
            _check("sentences:count", actual == contract.sentence_count, contract.sentence_count, actual)
        )
    if contract.bullet_count is not None:
        checks.append(
            _check("bullets:count", len(bullets) == contract.bullet_count, contract.bullet_count, len(bullets))
        )
        checks.append(
            _check(
                "bullets:exclusive",
                not non_bullets,
                "all non-empty lines are bullets",
                non_bullets,
                "introductory or trailing prose violates an exact bullet-only contract",
            )
        )
    if contract.numbered_item_count is not None:
        checks.append(
            _check(
                "numbered_items:count",
                len(numbered) == contract.numbered_item_count,
                contract.numbered_item_count,
                len(numbered),
            )
        )
        checks.append(
            _check(
                "numbered_items:exclusive",
                not non_numbered,
                "all non-empty lines are numbered items",
                non_numbered,
                "introductory or trailing prose violates an exact numbered-only contract",
            )
        )

    if contract.allowed_labels:
        observed = _leading_label(answer, contract.allowed_labels)
        checks.append(
            _check(
                "classification:label",
                observed is not None,
                contract.allowed_labels,
                observed,
                "the classification label must lead the answer",
            )
        )
    if contract.justification_sentence_count is not None:
        justification = _justification_text(answer, contract.allowed_labels)
        actual = count_sentences(justification)
        checks.append(
            _check(
                "justification:sentence_count",
                actual == contract.justification_sentence_count,
                contract.justification_sentence_count,
                actual,
            )
        )

    checks.extend(_word_limit_checks(answer, contract.word_limits, bullets, numbered))

    for entity_type in contract.ner_types:
        present = bool(re.search(rf"(?<!\w){re.escape(entity_type)}(?!\w)", answer, re.IGNORECASE))
        checks.append(
            _check(
                f"ner:type_label:{entity_type}",
                present,
                f"at least one {entity_type} label",
                "present" if present else "missing",
                "this checks label presence only, not entity completeness or correctness",
            )
        )

    if contract.python_function_name is not None:
        checks.append(_function_check(answer, contract.python_function_name))

    if any(check.status is ValidationStatus.FAIL for check in checks):
        status = ValidationStatus.FAIL
    elif contract.issues or any(
        check.status is ValidationStatus.INDETERMINATE for check in checks
    ):
        status = ValidationStatus.INDETERMINATE
    else:
        status = ValidationStatus.PASS
    return ValidationReport(status, tuple(checks), contract.issues)


__all__ = [
    "ValidationCheck",
    "ValidationReport",
    "ValidationStatus",
    "count_sentences",
    "count_words",
    "validate_answer",
]

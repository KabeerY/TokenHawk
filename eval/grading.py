"""Conservative deterministic grading helpers.

Objective checks can verify a result.  Surface-form concept checks are always
marked heuristic and therefore produce ``verified_correct=None`` even when all
rubric checks pass.  They are useful regression signals, not a replacement for
the hackathon's semantic judge.
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Iterable, Mapping

from .schema import CodeRequirement, ConceptRequirement, EntityRequirement, EvalTask


class AssessmentKind(str, Enum):
    OBJECTIVE = "objective"
    STRONG_EVIDENCE = "strong_evidence"
    HEURISTIC = "heuristic"


class Verdict(str, Enum):
    VERIFIED_PASS = "verified_pass"
    VERIFIED_FAIL = "verified_fail"
    REVIEW_NEEDED = "review_needed"


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    kind: AssessmentKind
    detail: str = ""


@dataclass(frozen=True)
class ScoreResult:
    task_id: str
    rubric_pass: bool
    verified_correct: bool | None
    verdict: Verdict
    checks: tuple[CheckResult, ...]

    @property
    def requires_review(self) -> bool:
        return self.verified_correct is None

    @property
    def check_fraction(self) -> float:
        return sum(check.passed for check in self.checks) / len(self.checks)


@dataclass(frozen=True)
class BatchScore:
    required_correct: int
    task_count: int
    verified_correct_count: int
    verified_incorrect_count: int
    review_needed_count: int
    rubric_pass_count: int
    confirmed_pass: bool
    possible_pass: bool
    rubric_proxy_pass: bool
    results: tuple[ScoreResult, ...]


def required_correct_count(task_count: int, pass_rate: float = 0.80, pass_k: int | None = None) -> int:
    if task_count < 1:
        raise ValueError("task_count must be positive")
    if pass_k is not None:
        if not 0 <= pass_k <= task_count:
            raise ValueError("pass_k must lie between zero and task_count")
        return pass_k
    if not 0 < pass_rate <= 1:
        raise ValueError("pass_rate must lie in (0, 1]")
    return math.ceil(pass_rate * task_count)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def _concept_check(requirement: ConceptRequirement, answer: str, prefix: str = "concept") -> CheckResult:
    haystack = _normalize(answer)
    found = any(_normalize(alt) in haystack for alt in requirement.alternatives)
    return CheckResult(f"{prefix}:{requirement.name}", found, AssessmentKind.HEURISTIC)


_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d[\d,]*)(?:\.\d+)?(?:/\d+)?")


def _numbers(text: str) -> tuple[Decimal, ...]:
    values: list[Decimal] = []
    for raw in _NUMBER_RE.findall(text):
        raw = raw.replace(",", "")
        try:
            if "/" in raw:
                numerator, denominator = raw.split("/", 1)
                values.append(Decimal(numerator) / Decimal(denominator))
            else:
                values.append(Decimal(raw))
        except (InvalidOperation, ZeroDivisionError):
            continue
    return tuple(values)


def _sentence_count(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    endings = re.findall(r"[.!?]+(?=(?:[\"']|\s|$))", stripped)
    return len(endings) if endings else 1


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)


def _format_checks(task: EvalTask, answer: str) -> list[CheckResult]:
    fmt = task.rubric.format
    if fmt is None:
        return []
    checks: list[CheckResult] = []
    bullets = [m.group(1).strip() for line in answer.splitlines() if (m := re.match(r"^\s*[-*•]\s+(.+)$", line))]
    numbered = [m.group(1).strip() for line in answer.splitlines() if (m := re.match(r"^\s*\d+[.)]\s+(.+)$", line))]
    if fmt.sentence_count is not None:
        actual = _sentence_count(answer)
        checks.append(CheckResult("format:sentence_count", actual == fmt.sentence_count, AssessmentKind.OBJECTIVE, f"expected {fmt.sentence_count}, got {actual}"))
    if fmt.bullet_count is not None:
        checks.append(CheckResult("format:bullet_count", len(bullets) == fmt.bullet_count, AssessmentKind.OBJECTIVE, f"expected {fmt.bullet_count}, got {len(bullets)}"))
    if fmt.numbered_item_count is not None:
        checks.append(CheckResult("format:numbered_item_count", len(numbered) == fmt.numbered_item_count, AssessmentKind.OBJECTIVE, f"expected {fmt.numbered_item_count}, got {len(numbered)}"))
    if fmt.max_words_per_bullet is not None:
        counts = [_words(item) for item in bullets]
        checks.append(CheckResult("format:max_words_per_bullet", bool(bullets) and all(len(x) <= fmt.max_words_per_bullet for x in counts), AssessmentKind.OBJECTIVE))
    if fmt.max_words_per_numbered_item is not None:
        counts = [_words(item) for item in numbered]
        checks.append(CheckResult("format:max_words_per_numbered_item", bool(numbered) and all(len(x) <= fmt.max_words_per_numbered_item for x in counts), AssessmentKind.OBJECTIVE))
    total = len(_words(answer))
    if fmt.max_total_words is not None:
        checks.append(CheckResult("format:max_total_words", total <= fmt.max_total_words, AssessmentKind.OBJECTIVE, f"got {total}"))
    if fmt.exact_total_words is not None:
        checks.append(CheckResult("format:exact_total_words", total == fmt.exact_total_words, AssessmentKind.OBJECTIVE, f"expected {fmt.exact_total_words}, got {total}"))
    return checks


_TYPE_ALIASES = {
    "PERSON": ("PERSON", "PER"),
    "ORGANIZATION": ("ORGANIZATION", "ORGANISATION", "ORG"),
    "LOCATION": ("LOCATION", "LOC", "PLACE"),
    "DATE": ("DATE",),
}


def _entity_check(expected: EntityRequirement, answer: str) -> CheckResult:
    aliases = _TYPE_ALIASES.get(expected.entity_type.upper(), (expected.entity_type.upper(),))
    entity = re.escape(expected.text)
    kind = "(?:" + "|".join(re.escape(alias) for alias in aliases) + ")"
    separators = r"\s*(?:\(|\[|:|=|-)?\s*"
    patterns = (
        rf"(?i)(?<!\w){entity}(?!\w){separators}{kind}\b",
        rf"(?i)\b{kind}{separators}(?<!\w){entity}(?!\w)",
    )
    passed = any(re.search(pattern, answer) for pattern in patterns)
    kind = AssessmentKind.STRONG_EVIDENCE if passed else AssessmentKind.OBJECTIVE
    return CheckResult(f"entity:{expected.text}:{expected.entity_type}", passed, kind)


def _assignment_check(key: str, value: str, answer: str) -> CheckResult:
    key_re, value_re = re.escape(key), re.escape(value)
    patterns = (
        rf"(?i)(?<!\w){key_re}(?!\w)\s*(?:=|:|is|owns|has)\s*(?:the\s+)?{value_re}(?!\w)",
        rf"(?i)(?<!\w){value_re}(?!\w)\s*(?:belongs to|is owned by|goes to)\s*{key_re}(?!\w)",
    )
    passed = any(re.search(p, answer) for p in patterns)
    kind = AssessmentKind.STRONG_EVIDENCE if passed else AssessmentKind.OBJECTIVE
    return CheckResult(f"assignment:{key}={value}", passed, kind)


def _strip_code_fence(answer: str) -> str:
    stripped = answer.strip()
    match = re.fullmatch(r"```(?:python)?\s*\n?(.*?)\n?```", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


_CODE_RUNNER = r'''
import builtins, contextlib, io, json, resource, sys
payload = json.load(sys.stdin)
sink = io.StringIO()
try:
    memory_limit = 256 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
except (AttributeError, OSError, ValueError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
except (AttributeError, OSError, ValueError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
except (AttributeError, OSError, ValueError):
    pass
sys.setrecursionlimit(2000)
safe_names = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
    "float", "int", "len", "list", "map", "max", "min", "pow", "range",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple",
    "zip", "ArithmeticError", "IndexError", "KeyError", "TypeError",
    "ValueError", "ZeroDivisionError",
)
safe_builtins = {name: getattr(builtins, name) for name in safe_names}
namespace = {"__builtins__": safe_builtins}
with contextlib.redirect_stdout(sink):
    exec(compile(payload["source"], "<candidate>", "exec"), namespace)
fn = namespace[payload["function_name"]]
def norm(value):
    if isinstance(value, tuple): return [norm(x) for x in value]
    if isinstance(value, list): return [norm(x) for x in value]
    if isinstance(value, dict): return {str(k): norm(v) for k, v in value.items()}
    return value
results = []
for test in payload["tests"]:
    try:
        with contextlib.redirect_stdout(sink):
            actual = fn(*test["args"], **test["kwargs"])
        results.append({"passed": norm(actual) == norm(test["expected"]), "actual": norm(actual)})
    except BaseException as exc:
        results.append({"passed": False, "error": type(exc).__name__})
print(json.dumps(results, separators=(",", ":")))
'''


def _code_check(requirement: CodeRequirement, answer: str) -> CheckResult:
    source = _strip_code_fence(answer)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, f"syntax error: {exc.msg}")
    banned_names = {"eval", "exec", "open", "compile", "input", "__import__", "globals", "locals", "vars"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "disallowed construct")
        if isinstance(node, ast.Name) and node.id in banned_names:
            return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, f"disallowed name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "dunder access disallowed")
    top_level_ok = all(isinstance(node, ast.FunctionDef) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)) for node in tree.body)
    if not top_level_ok:
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "top-level executable code disallowed")
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == requirement.function_name for node in tree.body):
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, f"missing function {requirement.function_name}")
    payload = {"source": source, "function_name": requirement.function_name, "tests": [test.to_dict() for test in requirement.tests]}
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", _CODE_RUNNER],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=requirement.timeout_seconds,
            check=False,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "timed out")
    if completed.returncode != 0:
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "candidate process failed")
    try:
        outcomes = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return CheckResult("code:tests", False, AssessmentKind.OBJECTIVE, "invalid test-runner output")
    passed = len(outcomes) == len(requirement.tests) and all(item.get("passed") for item in outcomes)
    failures = sum(not item.get("passed", False) for item in outcomes)
    # A failing executable test is a definite failure. Passing a finite test
    # suite is strong evidence, but it is not a proof for an open-ended input
    # domain and therefore still requires semantic/specification review.
    kind = AssessmentKind.STRONG_EVIDENCE if passed else AssessmentKind.OBJECTIVE
    return CheckResult("code:tests", passed, kind, f"{failures} of {len(requirement.tests)} tests failed")


def grade_answer(task: EvalTask, answer: str) -> ScoreResult:
    if not isinstance(answer, str) or not answer.strip():
        check = CheckResult("answer:nonempty", False, AssessmentKind.OBJECTIVE)
        return ScoreResult(task.task_id, False, False, Verdict.VERIFIED_FAIL, (check,))
    checks: list[CheckResult] = []
    checks.extend(_concept_check(item, answer) for item in task.rubric.concepts)
    observed_numbers = _numbers(answer)
    for expected in task.rubric.numbers:
        target, tolerance = Decimal(expected.value), Decimal(expected.tolerance)
        passed = any(abs(value - target) <= tolerance for value in observed_numbers)
        kind = AssessmentKind.STRONG_EVIDENCE if passed else AssessmentKind.OBJECTIVE
        checks.append(CheckResult(f"number:{expected.label}", passed, kind))
    if task.rubric.accepted_labels:
        leading = _normalize(answer).split(maxsplit=1)[0] if _normalize(answer) else ""
        accepted = {_normalize(label) for label in task.rubric.accepted_labels}
        checks.append(CheckResult("sentiment:label", leading in accepted, AssessmentKind.OBJECTIVE, f"got {leading!r}"))
    checks.extend(_concept_check(item, answer, "positive_evidence") for item in task.rubric.positive_evidence)
    checks.extend(_concept_check(item, answer, "negative_evidence") for item in task.rubric.negative_evidence)
    checks.extend(_entity_check(item, answer) for item in task.rubric.entities)
    checks.extend(_assignment_check(key, value, answer) for key, value in task.rubric.assignments)
    if task.rubric.ordered_items:
        normalized = _normalize(answer)
        positions = [normalized.find(_normalize(item)) for item in task.rubric.ordered_items]
        passed = all(pos >= 0 for pos in positions) and positions == sorted(positions) and len(set(positions)) == len(positions)
        kind = AssessmentKind.STRONG_EVIDENCE if passed else AssessmentKind.OBJECTIVE
        checks.append(CheckResult("logic:ordered_items", passed, kind))
    checks.extend(_format_checks(task, answer))
    if task.rubric.code is not None:
        checks.append(_code_check(task.rubric.code, answer))
    rubric_pass = all(check.passed for check in checks)
    objective_fail = any(not check.passed for check in checks if check.kind is AssessmentKind.OBJECTIVE)
    has_review_evidence = any(check.kind is not AssessmentKind.OBJECTIVE for check in checks)
    if objective_fail:
        verified_correct: bool | None = False
        verdict = Verdict.VERIFIED_FAIL
    elif has_review_evidence:
        verified_correct = None
        verdict = Verdict.REVIEW_NEEDED
    else:
        verified_correct = rubric_pass
        verdict = Verdict.VERIFIED_PASS if rubric_pass else Verdict.VERIFIED_FAIL
    return ScoreResult(task.task_id, rubric_pass, verified_correct, verdict, tuple(checks))


def grade_batch(
    tasks: Iterable[EvalTask],
    answers: Mapping[str, str],
    *,
    pass_rate: float = 0.80,
    pass_k: int | None = None,
) -> BatchScore:
    task_tuple = tuple(tasks)
    if not task_tuple:
        raise ValueError("cannot grade an empty batch")
    ids = [task.task_id for task in task_tuple]
    if len(ids) != len(set(ids)):
        raise ValueError("batch contains duplicate task IDs")
    results = tuple(grade_answer(task, answers.get(task.task_id, "")) for task in task_tuple)
    required = required_correct_count(len(results), pass_rate, pass_k)
    correct = sum(result.verified_correct is True for result in results)
    incorrect = sum(result.verified_correct is False for result in results)
    review = sum(result.verified_correct is None for result in results)
    rubric_passes = sum(result.rubric_pass for result in results)
    return BatchScore(
        required_correct=required,
        task_count=len(results),
        verified_correct_count=correct,
        verified_incorrect_count=incorrect,
        review_needed_count=review,
        rubric_pass_count=rubric_passes,
        confirmed_pass=correct >= required,
        possible_pass=(correct + review) >= required,
        rubric_proxy_pass=rubric_passes >= required,
        results=results,
    )

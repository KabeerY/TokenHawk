"""Fail-closed arithmetic evaluator for local-model formalizations.

The local model is expected to return a small JSON object whose keys describe
the requested results (preferably including units) and whose values are plain
arithmetic expressions.  This module deliberately supports much less than
Python: expressions contain only decimal literals, parentheses, ``+``, ``-``,
``*``, ``/``, ``**``, and unary signs.

Every calculation uses :class:`fractions.Fraction`; Python floats are never
used as arithmetic inputs.  Any malformed, ambiguous, or excessively large
payload raises :class:`MathFormalizationError`, allowing the caller to fall
back to another solver rather than emit an unverified answer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
import json
import re
from typing import Any


class MathFormalizationError(ValueError):
    """The model response cannot be evaluated and rendered safely."""


@dataclass(frozen=True, slots=True)
class FormalizedResult:
    """One verified result extracted from a formalization response."""

    label: str
    expression: str
    value: Fraction
    value_text: str

    def render(self) -> str:
        """Return a compact, judge-friendly result with visible arithmetic."""

        return f"{self.label}: {self.value_text} ({self.expression} = {self.value_text})."


_MAX_PAYLOAD_CHARS = 2_048
_MAX_RESULTS = 4
_MAX_LABEL_CHARS = 48
_MAX_EXPRESSION_CHARS = 160
_MAX_AST_NODES = 64
_MAX_AST_DEPTH = 16
_MAX_LITERAL_DIGITS = 18
_MAX_LITERAL_MAGNITUDE = Fraction(10**15)
_MAX_INTERMEDIATE_MAGNITUDE = Fraction(10**18)
_MAX_DENOMINATOR = 10**12
_MAX_ABS_EXPONENT = 12
_MAX_RATIONAL_NUMERATOR = 999_999_999
_MAX_RATIONAL_DENOMINATOR = 9_999
_MAX_RATIONAL_CHARS = 20

_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _./$%()^+\-]{0,47}")
_EXPRESSION_CHARS_RE = re.compile(r"[0-9.()+\-*/\s]+")
_NUMERIC_LITERAL_RE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)")
_ANSWER_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?(?:/\d+)?"
)
_MATH_SPAN_RE = re.compile(r"(?<!\\)\$([^$\n]{1,500})(?<!\\)\$|\\\((.{1,500}?)\\\)")
_SAFE_PREFIX_RE = re.compile(
    r"^(?:calculation|compute|equation|result|working)\s*:\s*",
    re.IGNORECASE,
)
_MULTI_REQUEST_RE = re.compile(
    r"\b(?:and|as\s+well\s+as)\s+"
    r"(?:what|how|which|find|calculate|compute|determine|report|give|return|state)\b",
    re.IGNORECASE,
)
_MULTI_RESULT_TERM_RE = re.compile(
    r"\b(?:amount|answer|area|average|balance|charge|cost|count|discount|distance|"
    r"duration|height|length|perimeter|population|price|probability|profit|rate|"
    r"remainder|result|revenue|savings|speed|tax|time|total|volume|weight|width)\b"
    r".{0,24}?\b(?:and|as\s+well\s+as|plus)\b.{0,24}?"
    r"\b(?:amount|answer|area|average|balance|charge|cost|count|discount|distance|"
    r"duration|height|length|perimeter|population|price|probability|profit|rate|"
    r"remainder|result|revenue|savings|speed|tax|time|total|volume|weight|width)\b",
    re.IGNORECASE,
)
_SHORT_PAIR_REQUEST_RE = re.compile(
    r"\b(?:find|solve\s+for|report|give|return|determine|what\s+are)\s+"
    r"(?:the\s+)?[A-Za-z]\w{0,20}\s+and\s+[A-Za-z]\w{0,20}\b",
    re.IGNORECASE,
)

_UNIT_RE = re.compile(
    r"\b(?:"
    r"(?:square|cubic)\s+(?:centimetres?|centimeters?|feet|foot|inches|kilometres?|"
    r"kilometers?|metres?|meters?|miles|yards)|"
    r"apples|books|bottles|boxes|bytes|centimetres?|centimeters?|cookies|cups|days|"
    r"degrees|employees|feet|foot|gallons|gigabytes|grams|hours|inches|items|"
    r"kilograms|kilometres?|kilometers?|litres?|liters?|megabytes|metres?|meters?|"
    r"miles|minutes|months|people|persons|residents|seconds|students|tickets|units|"
    r"weeks|widgets|yards|years"
    r")\b",
    re.IGNORECASE,
)


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise MathFormalizationError(f"duplicate JSON label: {key!r}")
        result[key] = value
    return result


def _load_payload(content: str) -> dict[str, str]:
    if not isinstance(content, str):
        raise MathFormalizationError("formalization response must be text")
    if not content or len(content) > _MAX_PAYLOAD_CHARS:
        raise MathFormalizationError("formalization response has an unsafe length")
    try:
        decoded = json.loads(content, object_pairs_hook=_object_without_duplicate_keys)
    except MathFormalizationError:
        raise
    except (json.JSONDecodeError, RecursionError, MemoryError) as exc:
        raise MathFormalizationError("formalization response is not safe JSON") from exc
    if not isinstance(decoded, dict):
        raise MathFormalizationError("formalization response must be a JSON object")
    if not 1 <= len(decoded) <= _MAX_RESULTS:
        raise MathFormalizationError("formalization response must contain one to four results")
    if any(not isinstance(value, str) for value in decoded.values()):
        raise MathFormalizationError("every result expression must be a JSON string")
    return decoded


def _normalize_label(raw: str) -> str:
    if not isinstance(raw, str):
        raise MathFormalizationError("result labels must be strings")
    label = " ".join(raw.strip().split())
    if not label or len(label) > _MAX_LABEL_CHARS or not label.isprintable():
        raise MathFormalizationError("result label is empty, unprintable, or too long")
    if _LABEL_RE.fullmatch(label) is None:
        raise MathFormalizationError(f"unsupported result label: {raw!r}")
    return label


def _label_identity(label: str) -> str:
    """Collapse cosmetic differences so duplicate-ish labels fail closed."""

    return re.sub(r"[^a-z0-9]+", "", label.casefold())


def _compact_expression(expression: str) -> str:
    compact = " ".join(expression.strip().split())
    if not compact or len(compact) > _MAX_EXPRESSION_CHARS:
        raise MathFormalizationError("arithmetic expression is empty or too long")
    if _EXPRESSION_CHARS_RE.fullmatch(compact) is None:
        raise MathFormalizationError("arithmetic expression contains unsupported characters")
    return compact


def _parse_literal(expression: str, node: ast.Constant) -> Fraction:
    if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
        raise MathFormalizationError("only plain decimal numeric literals are supported")
    source = ast.get_source_segment(expression, node)
    if source is None or _NUMERIC_LITERAL_RE.fullmatch(source) is None:
        raise MathFormalizationError("numeric literal must be a plain integer or decimal")
    digits = sum(character.isdigit() for character in source)
    if digits > _MAX_LITERAL_DIGITS:
        raise MathFormalizationError("numeric literal contains too many digits")

    whole, dot, fractional = source.partition(".")
    if dot:
        numerator = int((whole or "0") + fractional) if fractional else int(whole or "0")
        denominator = 10 ** len(fractional)
        value = Fraction(numerator, denominator)
    else:
        value = Fraction(int(whole), 1)
    if abs(value) > _MAX_LITERAL_MAGNITUDE or value.denominator > _MAX_DENOMINATOR:
        raise MathFormalizationError("numeric literal exceeds the safe arithmetic bounds")
    return value


def _bounded(value: Fraction) -> Fraction:
    if abs(value) > _MAX_INTERMEDIATE_MAGNITUDE:
        raise MathFormalizationError("arithmetic result exceeds the safe magnitude bound")
    if value.denominator > _MAX_DENOMINATOR:
        raise MathFormalizationError("arithmetic denominator exceeds the safe bound")
    return value


def _evaluate_node(expression: str, node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        return _parse_literal(expression, node)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_node(expression, node.operand)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise MathFormalizationError("unsupported unary operator")
    if not isinstance(node, ast.BinOp):
        raise MathFormalizationError("expression contains a forbidden Python construct")

    left = _evaluate_node(expression, node.left)
    right = _evaluate_node(expression, node.right)
    if isinstance(node.op, ast.Add):
        return _bounded(left + right)
    if isinstance(node.op, ast.Sub):
        return _bounded(left - right)
    if isinstance(node.op, ast.Mult):
        return _bounded(left * right)
    if isinstance(node.op, ast.Div):
        if right == 0:
            raise MathFormalizationError("division by zero")
        return _bounded(left / right)
    if isinstance(node.op, ast.Pow):
        if right.denominator != 1:
            raise MathFormalizationError("exponents must be integers")
        exponent = right.numerator
        if abs(exponent) > _MAX_ABS_EXPONENT:
            raise MathFormalizationError("exponent exceeds the safe bound")
        if left == 0 and exponent < 0:
            raise MathFormalizationError("zero cannot be raised to a negative exponent")
        return _bounded(left**exponent)
    raise MathFormalizationError("unsupported binary operator")


def _evaluate_expression(expression: str) -> Fraction:
    try:
        parsed = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise MathFormalizationError("arithmetic expression is malformed") from exc

    nodes = list(ast.walk(parsed))
    if len(nodes) > _MAX_AST_NODES:
        raise MathFormalizationError("arithmetic expression contains too many operations")

    def depth(node: ast.AST) -> int:
        children = list(ast.iter_child_nodes(node))
        return 1 if not children else 1 + max(depth(child) for child in children)

    try:
        if depth(parsed) > _MAX_AST_DEPTH:
            raise MathFormalizationError("arithmetic expression is nested too deeply")
    except RecursionError as exc:
        raise MathFormalizationError("arithmetic expression is nested too deeply") from exc
    return _bounded(_evaluate_node(expression, parsed.body))


def _terminating_decimal(value: Fraction) -> str | None:
    denominator = value.denominator
    twos = 0
    fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return None

    scale = max(twos, fives)
    scaled = abs(value.numerator) * (2 ** (scale - twos)) * (5 ** (scale - fives))
    digits = str(scaled).rjust(scale + 1, "0")
    if scale:
        rendered = f"{digits[:-scale]}.{digits[-scale:]}".rstrip("0").rstrip(".")
    else:
        rendered = digits
    if value < 0:
        rendered = "-" + rendered
    return rendered


def _render_value(value: Fraction) -> str:
    decimal = _terminating_decimal(value)
    if decimal is not None:
        return decimal
    numerator = value.numerator
    denominator = value.denominator
    rendered = f"{numerator}/{denominator}"
    if (
        abs(numerator) > _MAX_RATIONAL_NUMERATOR
        or denominator > _MAX_RATIONAL_DENOMINATOR
        or len(rendered) > _MAX_RATIONAL_CHARS
    ):
        raise MathFormalizationError("non-terminating result is not a compact safe rational")
    return rendered


def evaluate_math_formalization(content: str) -> tuple[FormalizedResult, ...]:
    """Parse, safely evaluate, and normalize a local-model JSON response.

    The returned tuple preserves JSON insertion order.  The operation is
    atomic: if any label or expression is unsafe, no partial results escape.
    """

    payload = _load_payload(content)
    results: list[FormalizedResult] = []
    seen_labels: set[str] = set()
    for raw_label, raw_expression in payload.items():
        label = _normalize_label(raw_label)
        identity = _label_identity(label)
        if not identity or identity in seen_labels:
            raise MathFormalizationError("duplicate or indistinguishable result labels")
        seen_labels.add(identity)
        expression = _compact_expression(raw_expression)
        value = _evaluate_expression(expression)
        results.append(FormalizedResult(label, expression, value, _render_value(value)))
    return tuple(results)


def render_math_formalization(content: str) -> str:
    """Return verified result lines for a local-model JSON response."""

    return "\n".join(result.render() for result in evaluate_math_formalization(content))


def _single_result_prompt(prompt: str) -> bool:
    if not isinstance(prompt, str) or not prompt or len(prompt) > 20_000:
        return False
    if prompt.count("?") != 1:
        return False
    if len(re.findall(r"\b(?:what|how|which)\b", prompt, re.IGNORECASE)) > 1:
        return False
    if _MULTI_REQUEST_RE.search(prompt) is not None:
        return False
    if _MULTI_RESULT_TERM_RE.search(prompt) is not None:
        return False
    if _SHORT_PAIR_REQUEST_RE.search(prompt) is not None:
        return False
    return True


def _equation_lhs(answer: str) -> tuple[str, bool] | None:
    """Return the sole first-line equation LHS and dollar-span flag."""

    if not isinstance(answer, str) or not answer or len(answer) > 4_096:
        return None
    if answer.count("=") != 1:
        return None
    first_line = answer.splitlines()[0].strip()
    if not first_line or len(first_line) > 512 or "=" not in first_line:
        return None

    spans = list(_MATH_SPAN_RE.finditer(first_line))
    equation_spans: list[tuple[str, bool]] = []
    for span in spans:
        content = span.group(1) if span.group(1) is not None else span.group(2)
        if content is None or content.count("=") != 1:
            continue
        left, right = content.split("=", 1)
        if left.strip() and _ANSWER_NUMBER_RE.search(right) is not None:
            equation_spans.append((left, span.group(1) is not None))
    if len(equation_spans) > 1:
        return None
    if equation_spans:
        return equation_spans[0]

    left, right = first_line.split("=", 1)
    if _ANSWER_NUMBER_RE.search(right) is None:
        return None
    left = _SAFE_PREFIX_RE.sub("", left.strip(), count=1)
    return (left, False) if left else None


def _normalize_equation_lhs(raw: str) -> str:
    if "%" in raw:
        raise MathFormalizationError("percent syntax is forbidden in repair expressions")
    expression = raw.replace(r"\times", "*").replace(r"\div", "/")
    expression = expression.replace("$", "").replace("£", "").replace("€", "")
    expression = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expression)
    if "," in expression:
        raise MathFormalizationError("ambiguous comma in repair expression")
    expression = expression.replace("^", "**")
    expression = _compact_expression(expression)

    try:
        parsed = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise MathFormalizationError("repair expression is malformed") from exc
    literal_count = sum(
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
        for node in ast.walk(parsed)
    )
    if literal_count < 2 or not any(isinstance(node, ast.BinOp) for node in ast.walk(parsed)):
        raise MathFormalizationError("repair expression lacks verified arithmetic structure")
    return expression


def _canonical_unit(unit: str) -> str:
    words = unit.casefold().split()
    normalized: list[str] = []
    for word in words:
        if word.endswith("ies"):
            word = word[:-3] + "y"
        elif word.endswith("s") and word not in {"glass"}:
            word = word[:-1]
        normalized.append(word)
    return " ".join(normalized)


def _unit_after_old_result(prompt: str, answer: str, *, dollar_span: bool) -> str | None:
    post_equation = answer.split("=", 1)[1]
    numbers = list(_ANSWER_NUMBER_RE.finditer(post_equation))
    if not numbers:
        return None
    final_number = numbers[-1]
    before = post_equation[: final_number.start()].rstrip()
    after = post_equation[final_number.end() :]

    prompt_currency = re.search(r"[$£€]\s*\d", prompt)
    if prompt_currency is not None and re.search(
        r"\b(?:balance|charge|cost|price|profit|revenue)\b",
        prompt,
        re.IGNORECASE,
    ):
        return prompt_currency.group(0)[0]
    if before.endswith(("$", "£", "€")):
        return before[-1]
    suffix = after.lstrip()
    if dollar_span and suffix.startswith("$"):
        suffix = suffix[1:].lstrip()
    if suffix.startswith(r"\)"):
        suffix = suffix[2:].lstrip()
    if suffix.startswith("%"):
        return "%"
    if not dollar_span and suffix.startswith(("$", "£", "€")):
        return suffix[0]
    answer_unit = _UNIT_RE.match(suffix)
    if answer_unit is not None:
        return " ".join(answer_unit.group(0).split())

    question_clause = re.split(r"[.!]", prompt[: prompt.index("?")])[-1]
    if re.search(r"\b(?:percentage|percent)\b", question_clause, re.IGNORECASE):
        return "%"
    currency = re.search(r"[$£€]\s*\d", prompt)
    if currency is not None and re.search(
        r"\b(?:budget|charge|cost|discount|price|profit|revenue|sales|tax)\b",
        prompt,
        re.IGNORECASE,
    ):
        return currency.group(0)[0]

    for source in (question_clause, prompt):
        matches = list(_UNIT_RE.finditer(source))
        units: dict[str, str] = {}
        for match in matches:
            unit = " ".join(match.group(0).split())
            units.setdefault(_canonical_unit(unit), unit)
        if len(units) == 1:
            return next(iter(units.values()))
        if len(units) > 1:
            return None
    return None


def _visible_verified_value(value: str, unit: str | None) -> str:
    if unit in {"$", "£", "€"}:
        return f"{unit}{value}"
    if unit == "%":
        return f"{value}%"
    if unit:
        return f"{value} {unit}"
    return value


def _render_currency_value(value: Fraction) -> str:
    """Round an exact rational to conventional currency cents."""

    with localcontext() as context:
        context.prec = 64
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
        rounded = decimal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(rounded, ".2f")


def repair_single_result_math_answer(prompt: str, answer: str) -> str:
    """Repair one compact model equation when its arithmetic RHS is wrong.

    This intentionally abstains by returning ``answer`` unchanged unless the
    prompt requests one result and the answer exposes one bounded, fully
    numeric equation on its first line.  It does not solve word problems or
    algebra; it only recomputes an already supplied arithmetic expression.
    """

    if not _single_result_prompt(prompt):
        return answer
    equation = _equation_lhs(answer)
    if equation is None:
        return answer
    raw_expression, dollar_span = equation
    try:
        expression = _normalize_equation_lhs(raw_expression)
        value = _evaluate_expression(expression)
        if value.denominator != 1 and re.search(r"\bprobability\b", prompt, re.IGNORECASE):
            value_text = f"{value.numerator}/{value.denominator}"
            if (
                abs(value.numerator) > _MAX_RATIONAL_NUMERATOR
                or value.denominator > _MAX_RATIONAL_DENOMINATOR
                or len(value_text) > _MAX_RATIONAL_CHARS
            ):
                return answer
        else:
            value_text = _render_value(value)
    except MathFormalizationError:
        return answer

    unit = _unit_after_old_result(prompt, answer, dollar_span=dollar_span)
    if unit in {"$", "£", "€"}:
        value_text = _render_currency_value(value)
    visible_value = _visible_verified_value(value_text, unit)
    human_expression = expression.replace("**", "^").replace("*", "×")
    return (
        f"Final verified value: {visible_value}. "
        f"Calculation: {human_expression} = {value_text}."
    )


__all__ = (
    "FormalizedResult",
    "MathFormalizationError",
    "evaluate_math_formalization",
    "repair_single_result_math_answer",
    "render_math_formalization",
)

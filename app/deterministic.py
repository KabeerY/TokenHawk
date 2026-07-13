"""High-precision, zero-token solvers for narrow objective prompt grammars.

This module is intentionally a *recognizer*, not a general natural-language
reasoner.  An answer is returned only after the whole supported prompt shape is
parsed and the resulting arithmetic, CSP, or code transformation is checked.
Unknown wording and contradictory or underdetermined tasks return ``None``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import re
from typing import Callable

from .classify import Category, classify_prompt
from .renderers import render_logic_assignments, render_numeric_result
from .solvers import CSPStatus, SolverError, solve_arithmetic, solve_csp


@dataclass(frozen=True, slots=True)
class DeterministicAttempt:
    """A locally proven answer plus an audit trail for routing decisions."""

    answer: str
    category: Category
    certified: bool
    evidence: tuple[str, ...]
    reason: str


_NUMBER = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\d+\/\d+)"
_MAX_PROMPT_CHARS = 20_000


def _terminating_fraction(value: Fraction) -> Decimal | None:
    denominator = value.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        return None
    return Decimal(value.numerator) / Decimal(value.denominator)


def _number(raw: str) -> Decimal | None:
    compact = raw.replace(",", "")
    try:
        if "/" in compact:
            numerator, denominator = compact.split("/", 1)
            if int(denominator) == 0:
                return None
            return _terminating_fraction(Fraction(int(numerator), int(denominator)))
        value = Decimal(compact)
    except (ArithmeticError, ValueError):
        return None
    return value if value.is_finite() else None


def _text(value: Decimal, *, places: int | None = None) -> str:
    if places is not None:
        return f"{value:.{places}f}"
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def _same_word(left: str, right: str) -> bool:
    def stem(value: str) -> str:
        lowered = value.casefold()
        return lowered[:-1] if lowered.endswith("s") else lowered

    return stem(left) == stem(right)


def _attempt(
    answer: str,
    category: Category,
    evidence: tuple[str, ...],
    reason: str,
) -> DeterministicAttempt:
    return DeterministicAttempt(answer, category, True, evidence, reason)


# ---------------------------------------------------------------------------
# Arithmetic prompt grammars


_INVENTORY_START = re.compile(
    rf"^\s*(?:A|An|The)\s+(?P<subject>[A-Za-z][A-Za-z -]{{0,30}}?)\s+"
    rf"(?:starts?\s+with|begins?\s+with|has|contains)\s+"
    rf"(?P<initial>{_NUMBER})\s+(?P<unit>[A-Za-z]+)\s*[.;]",
    re.IGNORECASE,
)
_INVENTORY_QUESTION = re.compile(
    r"\bHow\s+many\s+(?P<unit>[A-Za-z]+)\s+"
    r"(?:remain(?:\s+at\s+the\s+end(?:\s+of\s+[A-Za-z0-9]+)?)?|are\s+left)\s*\?\s*$",
    re.IGNORECASE,
)
_PERCENT_REMOVE = re.compile(
    rf"(?:(?:it|they)\s+)?(?:sells?|ships?|uses?|loses?|removes?)\s+"
    rf"(?P<number>{_NUMBER})\s*%"
    r"(?:\s+of\s+(?:its\s+|the\s+)?(?:current\s+|remaining\s+)?"
    r"(?:stock|inventory|them|items|units))?",
    re.IGNORECASE,
)
_ADD_STOCK = re.compile(
    rf"(?:(?:it|they)\s+)?(?:restocks?|receives?|adds?|gets?)\s+"
    rf"(?P<number>{_NUMBER})(?:\s+(?P<unit>[A-Za-z]+))?(?:\s+more)?",
    re.IGNORECASE,
)
_REMOVE_STOCK = re.compile(
    rf"(?:(?:it|they)\s+)?(?:sells?|ships?|uses?|loses?|removes?)\s+"
    rf"(?P<number>{_NUMBER})(?:\s+(?P<unit>[A-Za-z]+))?(?:\s+more)?",
    re.IGNORECASE,
)
_IMPLIED_MORE = re.compile(rf"(?P<number>{_NUMBER})\s+more\b", re.IGNORECASE)
_GAP_TOKEN = re.compile(
    r"(?:\s|[.,;])*"
    r"(?:(?:(?:and|then|next|finally|afterwards|after\s+that)\b|"
    r"in\s+(?:q\d+|the\s+(?:first|second|third|fourth)\s+quarter)\b|"
    r"on\s+[A-Za-z]+\b)(?:\s|[.,;])*)*",
    re.IGNORECASE,
)


def _inventory(prompt: str) -> DeterministicAttempt | None:
    start = _INVENTORY_START.match(prompt)
    question = _INVENTORY_QUESTION.search(prompt)
    if start is None or question is None or question.start() <= start.end():
        return None
    if not _same_word(start.group("unit"), question.group("unit")):
        return None

    initial = _number(start.group("initial"))
    if initial is None or initial < 0:
        return None
    unit = start.group("unit").casefold()
    middle = prompt[start.end() : question.start()]
    cursor = 0
    operations: list[tuple[str, Decimal]] = []

    while cursor < len(middle):
        gap_match = _GAP_TOKEN.match(middle, cursor)
        if gap_match is None:
            return None
        gap = middle[cursor : gap_match.end()]
        cursor = gap_match.end()
        if cursor == len(middle):
            break

        matches = (
            ("percent_remove", _PERCENT_REMOVE.match(middle, cursor)),
            ("add", _ADD_STOCK.match(middle, cursor)),
            ("remove", _REMOVE_STOCK.match(middle, cursor)),
            ("implied", _IMPLIED_MORE.match(middle, cursor)),
        )
        selected = next(((kind, match) for kind, match in matches if match), None)
        if selected is None:
            return None
        kind, match = selected
        assert match is not None
        if kind == "implied":
            if not operations or operations[-1][0] not in {"percent_remove", "remove"}:
                return None
            if re.search(r"\band\b", gap, re.IGNORECASE) is None:
                return None
            kind = "remove"
        explicit_unit = match.groupdict().get("unit")
        # In "receives 800 more", the optional unit-shaped token is the
        # continuation word, not a physical unit.
        if explicit_unit and explicit_unit.casefold() == "more":
            explicit_unit = None
        if explicit_unit and not _same_word(unit, explicit_unit):
            return None
        amount = _number(match.group("number"))
        if amount is None or amount < 0:
            return None
        if kind == "percent_remove" and amount > 100:
            return None
        operations.append((kind, amount))
        cursor = match.end()
        if len(operations) > 8:
            return None

    if not operations or not any(kind == "percent_remove" for kind, _ in operations):
        return None

    inputs: dict[str, object] = {
        "start": {"value": _text(initial), "unit": unit}
    }
    steps: list[dict[str, object]] = []
    current = "start"
    expression_parts = [_text(initial)]
    for index, (kind, amount) in enumerate(operations):
        output = f"v{index}"
        if kind == "percent_remove":
            steps.append(
                {
                    "name": output,
                    "op": "remaining_after_percent",
                    "args": [{"ref": current}, _text(amount)],
                }
            )
            expression_parts.append(f"- {_text(amount)}% of {_text(initial) if index == 0 else current}")
        else:
            quantity = f"q{index}"
            inputs[quantity] = {"value": _text(amount), "unit": unit}
            steps.append(
                {
                    "name": output,
                    "op": "add" if kind == "add" else "subtract",
                    "args": [{"ref": current}, {"ref": quantity}],
                }
            )
            expression_parts.append(("+ " if kind == "add" else "- ") + _text(amount))
        current = output

    try:
        solved = solve_arithmetic({"inputs": inputs, "steps": steps, "result": current})
    except SolverError:
        return None
    if any(entry.output.value < 0 for entry in solved.trace):
        return None
    answer = render_numeric_result(
        _text(solved.value),
        calculation=" ".join(expression_parts),
        units=unit,
        label="Remaining",
    )
    return _attempt(
        answer,
        Category.MATH,
        ("complete inventory grammar matched", f"{len(operations)} Decimal operations verified"),
        "Sequential quantities were parsed in stated order and executed by the bounded Decimal solver.",
    )


_DISCOUNT_TAX = re.compile(
    rf"^\s*(?:An?|The)\s+item\s+costs\s+\$(?P<price>{_NUMBER})\s*\.\s*"
    rf"A\s+(?P<discount>{_NUMBER})\s*%\s+discount\s+is\s+applied\s*,?\s*"
    rf"then\s+(?P<tax>{_NUMBER})\s*%\s+sales\s+tax\s+is\s+charged\s+"
    r"on\s+the\s+discounted\s+price\s*\.\s*"
    r"What\s+is\s+the\s+final\s+price\s*\?\s*$",
    re.IGNORECASE,
)


def _discount_tax(prompt: str) -> DeterministicAttempt | None:
    match = _DISCOUNT_TAX.fullmatch(prompt)
    if match is None:
        return None
    price, discount, tax = (_number(match.group(name)) for name in ("price", "discount", "tax"))
    if any(value is None for value in (price, discount, tax)):
        return None
    assert price is not None and discount is not None and tax is not None
    if price < 0 or not (0 <= discount <= 100) or not (0 <= tax <= 100):
        return None
    try:
        solved = solve_arithmetic(
            {
                "inputs": {"price": {"value": _text(price), "unit": "dollars"}},
                "steps": [
                    {"name": "discounted", "op": "remaining_after_percent", "args": [{"ref": "price"}, _text(discount)]},
                    {"name": "tax", "op": "percent_of", "args": [{"ref": "discounted"}, _text(tax)]},
                    {"name": "total", "op": "add", "args": [{"ref": "discounted"}, {"ref": "tax"}]},
                    {"name": "rounded", "op": "quantize", "args": [{"ref": "total"}, "0.01"]},
                ],
                "result": "rounded",
            }
        )
    except SolverError:
        return None
    answer = f"The final price is ${_text(solved.value, places=2)} after the {_text(discount)}% discount and {_text(tax)}% tax."
    return _attempt(
        answer,
        Category.MATH,
        ("discounted-price tax base stated explicitly", "Decimal result rounded half-up to cents"),
        "The discount and tax sequence matched a closed grammar and was executed exactly.",
    )


_RECIPE_COST = re.compile(
    rf"^\s*A\s+recipe\s+requires\s+(?P<amount>{_NUMBER})\s+(?P<measure>[A-Za-z]+)\s+"
    rf"of\s+(?P<ingredient>[A-Za-z][A-Za-z ]{{0,30}}?)\s+for\s+(?P<base>{_NUMBER})\s+"
    rf"(?P<product>[A-Za-z]+)\s*\.\s*How\s+much\s+(?P<ingredient2>[A-Za-z][A-Za-z ]{{0,30}}?)\s+"
    rf"is\s+needed\s+for\s+(?P<target>{_NUMBER})\s+(?P<product2>[A-Za-z]+)\s*\?\s*"
    rf"If\s+(?P<ingredient3>[A-Za-z][A-Za-z ]{{0,30}}?)\s+costs\s+\$(?P<price>{_NUMBER})\s+"
    rf"per\s+(?P<measure2>[A-Za-z]+)\s*,?\s*what\s+is\s+the\s+total\s+cost\s+"
    rf"of\s+(?P<ingredient4>[A-Za-z][A-Za-z ]{{0,30}}?)\s+for\s+(?P<target2>{_NUMBER})\s+"
    rf"(?P<product3>[A-Za-z]+)\s*\?\s*$",
    re.IGNORECASE,
)


def _recipe_cost(prompt: str) -> DeterministicAttempt | None:
    match = _RECIPE_COST.fullmatch(prompt)
    if match is None:
        return None
    ingredients = [match.group(name).strip().casefold() for name in ("ingredient", "ingredient2", "ingredient3", "ingredient4")]
    products = [match.group(name).casefold() for name in ("product", "product2", "product3")]
    if len(set(ingredients)) != 1 or len(set(products)) != 1:
        return None
    if not _same_word(match.group("measure"), match.group("measure2")):
        return None
    if match.group("target").replace(",", "") != match.group("target2").replace(",", ""):
        return None
    amount, base, target, price = (_number(match.group(name)) for name in ("amount", "base", "target", "price"))
    if any(value is None for value in (amount, base, target, price)):
        return None
    assert amount is not None and base is not None and target is not None and price is not None
    if amount < 0 or base <= 0 or target < 0 or price < 0:
        return None
    exact_amount = _terminating_fraction(Fraction(amount) * Fraction(target) / Fraction(base))
    if exact_amount is None:
        return None
    try:
        solved = solve_arithmetic(
            {
                "inputs": {
                    "amount": {"value": _text(amount), "unit": match.group("measure").casefold()},
                    "base": {"value": _text(base), "unit": products[0]},
                    "target": {"value": _text(target), "unit": products[0]},
                    "price": {"value": _text(price), "unit": "dollars_per_unit"},
                },
                "steps": [
                    {"name": "ratio", "op": "divide", "args": [{"ref": "target"}, {"ref": "base"}]},
                    {"name": "needed", "op": "multiply", "args": [{"ref": "amount"}, {"ref": "ratio"}]},
                    {"name": "raw_cost", "op": "multiply", "args": [{"ref": "needed"}, {"ref": "price"}], "unit": "dollars"},
                    {"name": "cost", "op": "quantize", "args": [{"ref": "raw_cost"}, "0.01"]},
                ],
                "result": "cost",
            }
        )
    except SolverError:
        return None
    measure = match.group("measure").casefold()
    if exact_amount != 1 and not measure.endswith("s"):
        measure += "s"
    answer = (
        f"{_text(target)} {match.group('product').casefold()} need {_text(exact_amount)} {measure} "
        f"of {ingredients[0]}, costing ${_text(solved.value, places=2)}."
    )
    return _attempt(
        answer,
        Category.MATH,
        ("all repeated ingredient, product, and unit references agree", "exact terminating proportion and cent cost verified"),
        "The proportional quantity and unit cost were executed with exact decimal arithmetic.",
    )


_FLOOR_COST = re.compile(
    rf"^\s*A\s+(?P<length>{_NUMBER})\s*m\s+by\s+(?P<width>{_NUMBER})\s*m\s+floor\s+"
    rf"uses\s+boxes\s+covering\s+(?P<coverage>{_NUMBER})\s*m(?:\^?2|²)\s+each\s*\.\s*"
    rf"Whole\s+boxes\s+cost\s+\$(?P<price>{_NUMBER})\s+apiece\s*\.\s*"
    r"How\s+many\s+boxes\s+are\s+needed\s*,?\s+and\s+what\s+is\s+their\s+total\s+cost\s*\?\s*$",
    re.IGNORECASE,
)


def _floor_cost(prompt: str) -> DeterministicAttempt | None:
    match = _FLOOR_COST.fullmatch(prompt)
    if match is None:
        return None
    values = [_number(match.group(name)) for name in ("length", "width", "coverage", "price")]
    if any(value is None for value in values):
        return None
    length, width, coverage, price = values
    assert length is not None and width is not None and coverage is not None and price is not None
    if length <= 0 or width <= 0 or coverage <= 0 or price < 0:
        return None
    try:
        solved = solve_arithmetic(
            {
                "inputs": {
                    "length": {"value": _text(length), "unit": "m"},
                    "width": {"value": _text(width), "unit": "m"},
                    "coverage": {"value": _text(coverage), "unit": "m2"},
                    "price": {"value": _text(price), "unit": "dollars_per_box"},
                },
                "steps": [
                    {"name": "area", "op": "multiply", "args": [{"ref": "length"}, {"ref": "width"}], "unit": "m2"},
                    {"name": "boxes", "op": "ceil_divide", "args": [{"ref": "area"}, {"ref": "coverage"}]},
                    {"name": "cost", "op": "multiply", "args": [{"ref": "boxes"}, {"ref": "price"}], "unit": "dollars"},
                ],
                "result": "cost",
            }
        )
    except SolverError:
        return None
    boxes = solved.values["boxes"].value
    return _attempt(
        f"The floor needs {_text(boxes)} whole boxes, costing ${_text(solved.value, places=2)} in total.",
        Category.MATH,
        ("rectangular area grammar matched", "box count was ceiling-divided before cost multiplication"),
        "Area, indivisible box count, and total cost were verified by the arithmetic solver.",
    )


# ---------------------------------------------------------------------------
# Simple bijection / ownership grammar


_NAME = r"[A-Z][A-Za-z'-]{0,30}"
_ATOM = r"[A-Za-z][A-Za-z'-]{0,30}"
_LIST_NAMES = rf"{_NAME}(?:\s*,\s*{_NAME})*(?:\s*,?\s+and\s+{_NAME})?"
_LIST_ATOMS = rf"{_ATOM}(?:\s*,\s*{_ATOM})*(?:\s*,?\s+(?:and|or)\s+{_ATOM})?"
_BIJECTION_INTRO = re.compile(
    rf"^\s*(?:(?P<count>Two|Three|Four|Five|Six|\d+)\s+"
    rf"(?:friends|people|owners|children)\s*,\s*)?"
    rf"(?P<people>{_LIST_NAMES})\s*,?\s+each\s+"
    rf"(?:owns?|has|have|choose|chooses)\s+(?:a\s+)?different\s+"
    rf"(?P<label>{_ATOM})\s*:\s*(?P<items>{_LIST_ATOMS})\s*\.\s*",
    re.IGNORECASE,
)
_COUNT_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _list(raw: str) -> list[str]:
    normalized = re.sub(r"\s*,?\s+(?:and|or)\s+", ",", raw, flags=re.IGNORECASE)
    return [value.strip() for value in normalized.split(",") if value.strip()]


def _comma_clauses(raw: str) -> list[str] | None:
    """Split a deliberately narrow comma-separated clue sentence.

    These deterministic recognizers must never silently ignore prose.  In
    particular, accepting a free-form ``and`` split could change the meaning
    of a clue, so the supported grammar requires comma-separated clauses (with
    an optional Oxford ``and`` on the last clause).
    """

    clauses = [
        clause.strip()
        for clause in re.split(r"\s*,\s*(?:and\s+)?", raw, flags=re.IGNORECASE)
    ]
    if not clauses or any(not clause for clause in clauses):
        return None
    return clauses


# ---------------------------------------------------------------------------
# Past-tense choice bijections


_CHOICE_INTRO = re.compile(
    rf"^\s*(?P<people>{_LIST_NAMES})\s*,?\s+each\s+chose\s+(?:a\s+)?different\s+"
    rf"(?P<label>{_ATOM})\s*:\s*(?P<items>{_LIST_ATOMS})\s*\.\s*",
    re.IGNORECASE,
)
_CHOICE_TAIL = re.compile(
    rf"(?P<clues>.+?)\s*\.\s*Which\s+(?P<label>{_ATOM})\s+did\s+each\s+"
    rf"person\s+choose\s*\?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CHOICE_DIRECT = re.compile(
    rf"^(?P<person>{_NAME})\s+(?:(?P<negative>did\s+not)\s+choose|chose)\s+"
    rf"(?:the\s+)?(?P<item>{_ATOM})$",
    re.IGNORECASE,
)
_CHOICE_INVERSE = re.compile(
    rf"^(?P<item>{_ATOM})\s+was\s+(?P<negative>not\s+)?(?P<person>{_NAME})"
    rf"['’]s\s+(?P<label>{_ATOM})$",
    re.IGNORECASE,
)


def _choice_bijection(prompt: str) -> DeterministicAttempt | None:
    intro = _CHOICE_INTRO.match(prompt)
    if intro is None:
        return None
    people = _list(intro.group("people"))
    items = _list(intro.group("items"))
    if not (2 <= len(people) == len(items) <= 6):
        return None
    if len({person.casefold() for person in people}) != len(people):
        return None
    if len({item.casefold() for item in items}) != len(items):
        return None

    tail = _CHOICE_TAIL.fullmatch(prompt[intro.end() :])
    if tail is None or not _same_word(intro.group("label"), tail.group("label")):
        return None
    clauses = _comma_clauses(tail.group("clues"))
    if clauses is None:
        return None

    people_lookup = {
        person.casefold(): (f"p{index}", person)
        for index, person in enumerate(people)
    }
    item_lookup = {item.casefold(): item for item in items}
    constraints: list[dict[str, object]] = [
        {
            "op": "all_different",
            "args": [{"var": f"p{index}"} for index in range(len(people))],
        }
    ]
    for clause in clauses:
        direct = _CHOICE_DIRECT.fullmatch(clause)
        inverse = _CHOICE_INVERSE.fullmatch(clause)
        if (direct is None) == (inverse is None):
            return None
        match = direct if direct is not None else inverse
        assert match is not None
        person = people_lookup.get(match.group("person").casefold())
        item = item_lookup.get(match.group("item").casefold())
        if person is None or item is None:
            return None
        if inverse is not None and not _same_word(intro.group("label"), match.group("label")):
            return None
        constraints.append(
            {
                "op": "neq" if match.group("negative") else "eq",
                "args": [{"var": person[0]}, {"value": item}],
            }
        )

    try:
        solved = solve_csp(
            {
                "domains": {f"p{index}": items for index in range(len(people))},
                "constraints": constraints,
            },
            max_states=10_000,
        )
    except SolverError:
        return None
    if solved.status is not CSPStatus.UNIQUE or not solved.exhaustive:
        return None
    solution = solved.solutions[0]
    assignments = [
        (person, str(solution[f"p{index}"]))
        for index, person in enumerate(people)
    ]
    return _attempt(
        render_logic_assignments(assignments),
        Category.LOGIC,
        (
            f"{len(people)}-way past-tense choice bijection parsed",
            f"unique exhaustive CSP solution after {solved.states_explored} states",
        ),
        "Every direct and inverse choice clue was consumed and exactly one complete assignment satisfies them.",
    )


def _bijection(prompt: str) -> DeterministicAttempt | None:
    intro = _BIJECTION_INTRO.match(prompt)
    if intro is None:
        return None
    people = _list(intro.group("people"))
    items = _list(intro.group("items"))
    if not (2 <= len(people) == len(items) <= 6):
        return None
    if len({value.casefold() for value in people}) != len(people) or len({value.casefold() for value in items}) != len(items):
        return None
    declared_count = intro.group("count")
    if declared_count:
        count = int(declared_count) if declared_count.isdigit() else _COUNT_WORDS.get(declared_count.casefold())
        if count != len(people):
            return None

    people_lookup = {value.casefold(): (f"p{index}", value) for index, value in enumerate(people)}
    item_lookup = {value.casefold(): value for value in items}
    constraints: list[dict[str, object]] = [
        {"op": "all_different", "args": [{"var": f"p{index}"} for index in range(len(people))]}
    ]
    query_item: str | None = None
    wants_all = False
    clue_count = 0
    tail = prompt[intro.end() :]
    segments = [segment.strip() for segment in re.findall(r"[^.;?]+[.;?]?", tail) if segment.strip()]
    if not segments:
        return None

    fact = re.compile(
        rf"^(?P<person>{_NAME})\s+(?P<negative>does\s+not\s+)?"
        rf"(?P<verb>owns?|has|have|chose|chooses?|choose)\s+(?:the\s+)?(?P<item>{_ATOM})[.;]?$",
        re.IGNORECASE,
    )
    who = re.compile(rf"^Who\s+owns\s+(?:the\s+)?(?P<item>{_ATOM})\s*\?$", re.IGNORECASE)
    all_directive = re.compile(
        r"^(?:Determine\s+every\s+owner(?:'s)?\s+[A-Za-z]+|"
        r"Give\s+(?:the\s+)?(?:complete|all)\s+(?:name=[A-Za-z]+\s+)?assignments|"
        r"answer\s+as\s+name=[A-Za-z]+\s+assignments)\s*[.;]?$",
        re.IGNORECASE,
    )

    for segment in segments:
        match = fact.fullmatch(segment)
        if match:
            person_entry = people_lookup.get(match.group("person").casefold())
            item = item_lookup.get(match.group("item").casefold())
            if person_entry is None or item is None:
                return None
            constraints.append(
                {
                    "op": "neq" if match.group("negative") else "eq",
                    "args": [{"var": person_entry[0]}, {"value": item}],
                }
            )
            clue_count += 1
            continue
        match = who.fullmatch(segment)
        if match:
            item = item_lookup.get(match.group("item").casefold())
            if item is None or query_item is not None or wants_all:
                return None
            query_item = item
            continue
        if all_directive.fullmatch(segment):
            if query_item is not None:
                return None
            wants_all = True
            continue
        return None

    if clue_count == 0 or (query_item is None and not wants_all):
        return None
    try:
        solved = solve_csp(
            {
                "domains": {f"p{index}": items for index in range(len(people))},
                "constraints": constraints,
            },
            max_states=10_000,
        )
    except SolverError:
        return None
    if solved.status is not CSPStatus.UNIQUE or not solved.exhaustive:
        return None
    solution = solved.solutions[0]
    assignments = [(person, str(solution[f"p{index}"])) for index, person in enumerate(people)]
    if query_item is not None:
        owners = [person for person, item in assignments if item.casefold() == query_item.casefold()]
        if len(owners) != 1:
            return None
        answer = f"{owners[0]} owns the {query_item}."
    else:
        answer = render_logic_assignments(assignments)
    return _attempt(
        answer,
        Category.LOGIC,
        (f"{len(people)}-way all-different domain parsed", f"unique exhaustive CSP solution after {solved.states_explored} states"),
        "Every clue matched the supported assignment grammar and the CSP had exactly one solution.",
    )


# ---------------------------------------------------------------------------
# Ordered-position grammar


_ORDER_COUNT = r"(?i:Two|Three|Four|Five|Six|Seven|Eight)|[2-8]"
_ORDER_LABEL = r"(?i:runners|items|people|contestants|participants|cars|books|teams)"
_ORDER_VERB = r"(?i:finished|finish|stand|stood|sit|sat|are|were|occupy|occupied)"
_ORDER_COUNT_INTRO = re.compile(
    rf"^\s*(?P<count>{_ORDER_COUNT})\s+(?P<label>{_ORDER_LABEL})\s+"
    rf"(?:each\s+)?{_ORDER_VERB}\s+(?:in\s+)?(?:different|distinct)\s+positions\s*\.\s*",
)
_ORDER_NAMED_INTRO = re.compile(
    rf"^\s*(?P<names>{_LIST_NAMES})\s+(?:each\s+)?{_ORDER_VERB}\s+"
    rf"(?:(?:in\s+)?(?:a\s+)?(?:different|distinct)\s+position|"
    rf"(?:in\s+)?(?:different|distinct)\s+positions)\s*\.\s*",
)
_ORDER_COUNT_NAMED_INTRO = re.compile(
    rf"^\s*(?P<count>{_ORDER_COUNT})\s+(?P<label>{_ORDER_LABEL})\s*"
    rf"(?P<open>\(|:|,|[-—])\s*(?P<names>{_LIST_NAMES})\s*"
    rf"(?P<close>\)|,|[-—])\s*(?:each\s+)?{_ORDER_VERB}\s+"
    rf"(?:in\s+)?(?:different|distinct)\s+positions\s*\.\s*",
)
_PROCESSED_ORDER_INTRO = re.compile(
    rf"^\s*(?P<count>{_ORDER_COUNT})\s+"
    rf"(?P<label>(?:laboratory\s+)?(?:samples|specimens)|items|jobs|tasks)\s+"
    rf"(?P<names>{_LIST_NAMES})\s+are\s+processed\s+once\s+each\s*\.\s*",
    re.IGNORECASE,
)
_PROCESSED_ORDER_TAIL = re.compile(
    r"(?P<clues>.+?)\s*\.\s*What\s+is\s+the\s+unique\s+processing\s+order\s*\?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
}
_ORDINAL_PATTERN = r"(?i:first|second|third|fourth|fifth|sixth|seventh|eighth)|[1-8](?:st|nd|rd|th)?"
_POSITION_FIXED = re.compile(
    rf"^(?P<name>{_NAME})\s+(?i:finished|came|placed|ranked|is|was)\s+"
    rf"(?:in\s+)?(?P<position>{_ORDINAL_PATTERN})(?:\s+(?i:place|position))?\s*[.;]?$"
)
_POSITION_NUMBERED = re.compile(
    rf"^(?P<name>{_NAME})\s+(?i:finished|came|placed|ranked|is|was)\s+"
    rf"(?i:in\s+position)\s+(?P<position>{_ORDINAL_PATTERN})\s*[.;]?$"
)
_POSITION_RELATION = re.compile(
    rf"^(?P<left>{_NAME})\s+(?:(?i:finished|came|placed|ranked|is|was)\s+)?"
    rf"(?P<immediate>(?i:immediately)\s+)?(?P<relation>(?i:before|after))\s+"
    rf"(?P<right>{_NAME})\s*[.;]?$"
)
_ORDER_REQUESTS = (
    re.compile(
        rf"^(?i:Give|Provide|State|What\s+is)\s+(?:the\s+)?(?i:complete|full)\s+"
        rf"(?:(?i:finishing)\s+)?(?i:order)(?:\s+(?i:from)\s+(?i:first)\s+"
        rf"(?i:to)\s+(?P<end>{_ORDINAL_PATTERN}|(?i:last)))?\s*[.?]?$"
    ),
    re.compile(
        rf"^(?i:List)\s+(?:all\s+)?(?:the\s+)?(?i:runners|items|people|contestants|"
        rf"participants|cars|books|teams)\s+(?i:in\s+(?:complete\s+)?order)"
        rf"(?:\s+(?i:from\s+first\s+to)\s+(?P<end>{_ORDINAL_PATTERN}|(?i:last)))?\s*[.?]?$"
    ),
)


def _declared_order_count(raw: str) -> int | None:
    if raw.isdigit():
        return int(raw)
    return {
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
    }.get(raw.casefold())


def _position_number(raw: str) -> int | None:
    lowered = raw.casefold()
    if lowered in _ORDINALS:
        return _ORDINALS[lowered]
    match = re.fullmatch(r"([1-8])(?:st|nd|rd|th)?", lowered)
    return int(match.group(1)) if match else None


def _processed_order(prompt: str) -> DeterministicAttempt | None:
    intro = _PROCESSED_ORDER_INTRO.match(prompt)
    if intro is None:
        return None
    count = _declared_order_count(intro.group("count"))
    names = _list(intro.group("names"))
    if count is None or not (2 <= count == len(names) <= 8):
        return None
    if len({name.casefold() for name in names}) != len(names):
        return None

    tail = _PROCESSED_ORDER_TAIL.fullmatch(prompt[intro.end() :])
    if tail is None:
        return None
    clauses = _comma_clauses(tail.group("clues"))
    if clauses is None:
        return None
    name_lookup = {
        name.casefold(): (f"o{index}", name)
        for index, name in enumerate(names)
    }
    constraints: list[dict[str, object]] = [
        {
            "op": "all_different",
            "args": [{"var": f"o{index}"} for index in range(count)],
        }
    ]
    for clause in clauses:
        relation = _POSITION_RELATION.fullmatch(clause)
        if relation is None:
            return None
        raw_left, raw_right = relation.group("left"), relation.group("right")
        if raw_left.casefold() == raw_right.casefold():
            return None
        left = name_lookup.get(raw_left.casefold())
        right = name_lookup.get(raw_right.casefold())
        if left is None or right is None:
            return None
        relation_name = relation.group("relation").casefold()
        if relation_name == "after":
            left, right = right, left
        operation = (
            "immediately_before"
            if relation.group("immediate") is not None
            else "before"
        )
        constraints.append(
            {"op": operation, "args": [{"var": left[0]}, {"var": right[0]}]}
        )

    try:
        solved = solve_csp(
            {
                "domains": {
                    f"o{index}": list(range(1, count + 1))
                    for index in range(count)
                },
                "constraints": constraints,
                "order": list(range(1, count + 1)),
            },
            max_states=200_000,
        )
    except SolverError:
        return None
    if solved.status is not CSPStatus.UNIQUE or not solved.exhaustive:
        return None
    solution = solved.solutions[0]
    ordered: list[str | None] = [None] * count
    for index, name in enumerate(names):
        position = solution[f"o{index}"]
        if (
            not isinstance(position, int)
            or not 1 <= position <= count
            or ordered[position - 1] is not None
        ):
            return None
        ordered[position - 1] = name
    if any(name is None for name in ordered):
        return None
    answer = ", ".join(name for name in ordered if name is not None) + "."
    return _attempt(
        answer,
        Category.LOGIC,
        (
            f"{count} named once-each processing positions parsed",
            f"unique exhaustive CSP solution after {solved.states_explored} states",
        ),
        "Every ordering clue was consumed and exactly one complete processing order satisfies them.",
    )


def _ordered_positions(prompt: str) -> DeterministicAttempt | None:
    count_intro = _ORDER_COUNT_INTRO.match(prompt)
    named_intro = _ORDER_NAMED_INTRO.match(prompt)
    count_named_intro = _ORDER_COUNT_NAMED_INTRO.match(prompt)
    intro_matches = [match for match in (count_named_intro, count_intro, named_intro) if match is not None]
    if len(intro_matches) != 1:
        return None
    intro = intro_matches[0]
    raw_count = intro.groupdict().get("count")
    declared_count = _declared_order_count(raw_count) if raw_count else None
    declared_names = _list(intro.group("names")) if intro.groupdict().get("names") else []
    if declared_names:
        if not (2 <= len(declared_names) <= 8):
            return None
        if len({name.casefold() for name in declared_names}) != len(declared_names):
            return None
        if declared_count is not None and declared_count != len(declared_names):
            return None
        count = len(declared_names)
    elif declared_count is not None:
        count = declared_count
    else:
        return None
    if count_named_intro is not None:
        opener = intro.group("open")
        closer = intro.group("close")
        if (opener == "(" and closer != ")") or (opener in {"-", "—"} and closer not in {"-", "—"}):
            return None

    parsed_clues: list[tuple[str, str, str | int | None]] = []
    discovered_names: list[str] = []
    request_count = 0
    tail = prompt[intro.end() :]
    segments = [segment.strip() for segment in re.findall(r"[^.;?]+[.;?]?", tail) if segment.strip()]
    if not segments:
        return None

    def remember(name: str) -> None:
        if name.casefold() not in {known.casefold() for known in discovered_names}:
            discovered_names.append(name)

    for segment in segments:
        request_match = next((match for pattern in _ORDER_REQUESTS if (match := pattern.fullmatch(segment))), None)
        if request_match is not None:
            request_count += 1
            endpoint = request_match.groupdict().get("end")
            if endpoint and endpoint.casefold() != "last" and _position_number(endpoint) != count:
                return None
            continue
        fixed = _POSITION_NUMBERED.fullmatch(segment) or _POSITION_FIXED.fullmatch(segment)
        if fixed is not None:
            name = fixed.group("name")
            position = _position_number(fixed.group("position"))
            if position is None or not 1 <= position <= count:
                return None
            remember(name)
            parsed_clues.append(("eq", name, position))
            continue
        relation = _POSITION_RELATION.fullmatch(segment)
        if relation is not None:
            left, right = relation.group("left"), relation.group("right")
            if left.casefold() == right.casefold():
                return None
            remember(left)
            remember(right)
            relation_name = relation.group("relation").casefold()
            immediate = relation.group("immediate") is not None
            if relation_name == "after":
                left, right = right, left
            parsed_clues.append(("immediately_before" if immediate else "before", left, right))
            continue
        return None

    if request_count != 1 or not parsed_clues:
        return None
    if declared_names:
        declared_lookup = {name.casefold(): name for name in declared_names}
        if any(name.casefold() not in declared_lookup for name in discovered_names):
            return None
        names = declared_names
    else:
        if len(discovered_names) != count:
            return None
        names = discovered_names

    name_lookup = {name.casefold(): (f"o{index}", name) for index, name in enumerate(names)}
    constraints: list[dict[str, object]] = [
        {"op": "all_different", "args": [{"var": f"o{index}"} for index in range(count)]}
    ]
    for operation, raw_left, raw_right in parsed_clues:
        left = name_lookup.get(raw_left.casefold())
        if left is None:
            return None
        if operation == "eq":
            assert isinstance(raw_right, int)
            constraints.append({"op": "eq", "args": [{"var": left[0]}, {"value": raw_right}]})
            continue
        assert isinstance(raw_right, str)
        right = name_lookup.get(raw_right.casefold())
        if right is None:
            return None
        constraints.append({"op": operation, "args": [{"var": left[0]}, {"var": right[0]}]})

    try:
        solved = solve_csp(
            {
                "domains": {f"o{index}": list(range(1, count + 1)) for index in range(count)},
                "constraints": constraints,
                "order": list(range(1, count + 1)),
            },
            max_states=200_000,
        )
    except SolverError:
        return None
    if solved.status is not CSPStatus.UNIQUE or not solved.exhaustive:
        return None
    solution = solved.solutions[0]
    ordered: list[str | None] = [None] * count
    for index, name in enumerate(names):
        position = solution[f"o{index}"]
        if not isinstance(position, int) or not 1 <= position <= count or ordered[position - 1] is not None:
            return None
        ordered[position - 1] = name
    if any(name is None for name in ordered):
        return None
    answer = "; ".join(f"{position}. {name}" for position, name in enumerate(ordered, 1)) + "."
    return _attempt(
        answer,
        Category.LOGIC,
        (f"{count} distinct ordered positions parsed", f"unique exhaustive CSP solution after {solved.states_explored} states"),
        "The full position-clue grammar was consumed and exactly one complete order satisfies every clue.",
    )


# ---------------------------------------------------------------------------
# Numbered truth-count ownership tables


_OBJECT_WORD = r"[A-Za-z][A-Za-z'-]{0,30}"
_OBJECT_PHRASE = rf"{_OBJECT_WORD}(?:\s+{_OBJECT_WORD}){{0,3}}"
_TRUTH_HOLDER_INTRO = re.compile(
    rf"^\s*Exactly\s+one\s+of\s+(?P<people>{_LIST_NAMES})\s+has\s+"
    rf"(?:a|an|the)\s+(?P<object>{_OBJECT_PHRASE})\s*\.\s*",
    re.IGNORECASE,
)
_TRUTH_HOLDER_TAIL = re.compile(
    rf"(?P<body>.+?)\s*Exactly\s+(?P<true_count>0|[1-9]\d*)\s+of\s+these\s+"
    rf"statements\s+are\s+true\s*\.\s*Who\s+has\s+(?:a|an|the)\s+"
    rf"(?P<object>{_OBJECT_PHRASE})\s*\?\s*"
    rf"(?:(?P<format>Answer\s+holder=name)\s*\.)?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_TRUTH_HOLDER_ENTRY = re.compile(
    r"\s*Statement\s+(?P<index>[1-9]\d*)\s*:\s*(?P<text>[^.]+)\.\s*",
    re.IGNORECASE | re.DOTALL,
)
_TRUTH_HOLDER_CLAUSE = re.compile(
    rf"^(?:a|an|the)\s+(?P<object>{_OBJECT_PHRASE})\s+is\s+"
    rf"(?P<negative>not\s+)?with\s+(?P<name>{_NAME})$",
    re.IGNORECASE,
)


def _truth_count_holder(prompt: str) -> DeterministicAttempt | None:
    intro = _TRUTH_HOLDER_INTRO.match(prompt)
    if intro is None:
        return None
    people = _list(intro.group("people"))
    if not 2 <= len(people) <= 8:
        return None
    people_lookup = {person.casefold(): person for person in people}
    if len(people_lookup) != len(people):
        return None

    object_text = " ".join(intro.group("object").split())
    normalized_object = object_text.casefold()
    tail = _TRUTH_HOLDER_TAIL.fullmatch(prompt[intro.end() :])
    if (
        tail is None
        or " ".join(tail.group("object").split()).casefold() != normalized_object
    ):
        return None

    entries: list[str] = []
    body = tail.group("body")
    cursor = 0
    while cursor < len(body):
        entry = _TRUTH_HOLDER_ENTRY.match(body, cursor)
        if entry is None or int(entry.group("index")) != len(entries) + 1:
            return None
        entries.append(entry.group("text").strip())
        cursor = entry.end()
        if len(entries) > 16:
            return None
    if not entries:
        return None

    statements: list[tuple[bool, str]] = []
    for text in entries:
        clause = _TRUTH_HOLDER_CLAUSE.fullmatch(text)
        if clause is None:
            return None
        if " ".join(clause.group("object").split()).casefold() != normalized_object:
            return None
        person = people_lookup.get(clause.group("name").casefold())
        if person is None:
            return None
        statements.append((clause.group("negative") is None, person))

    required_true = int(tail.group("true_count"))
    if required_true > len(statements):
        return None
    witnesses: list[str] = []
    for candidate in people:
        true_count = sum(
            (candidate.casefold() == person.casefold()) == positive
            for positive, person in statements
        )
        if true_count == required_true:
            witnesses.append(candidate)
    if len(witnesses) != 1:
        return None

    answer = (
        f"holder={witnesses[0]}"
        if tail.group("format") is not None
        else f"{witnesses[0]} has the {object_text}."
    )
    return _attempt(
        answer,
        Category.LOGIC,
        (
            f"{len(statements)} sequential numbered statements fully parsed",
            f"all {len(people)} declared holders exhaustively truth-tabled",
        ),
        f"Exactly one declared holder makes exactly {required_true} parsed statements true.",
    )


# ---------------------------------------------------------------------------
# Exactly-one-true culprit truth tables


_CULPRIT_INTRO = re.compile(
    rf"^\s*(?:A|An|The)\s+(?P<object>{_ATOM})\s+was\s+(?:taken|stolen)\s+by\s+"
    rf"exactly\s+one\s+of\s+(?P<people>{_LIST_NAMES})\s*\.\s*"
    rf"(?P<count>{_ORDER_COUNT})\s+statements\s+were\s+made\s*:\s*",
    re.IGNORECASE,
)
_CULPRIT_TAIL = re.compile(
    rf"(?P<body>.+?)\s*Exactly\s+one\s+statement\s+is\s+true\s*\.\s*"
    rf"Who\s+took\s+the\s+(?P<object>{_ATOM})\s*\?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CULPRIT_ENTRY = re.compile(
    r"\s*\((?P<index>\d+)\)\s*(?P<quote>['\"])(?P<text>.*?)(?P=quote)",
    re.DOTALL,
)
_CULPRIT_DIRECT = re.compile(
    rf"^(?P<name>{_NAME})\s+took\s+it\s*\.$",
    re.IGNORECASE,
)
_CULPRIT_NEGATIVE = re.compile(
    rf"^The\s+culprit\s+is\s+not\s+(?P<name>{_NAME})\s*\.$",
    re.IGNORECASE,
)


def _exactly_one_true_culprit(prompt: str) -> DeterministicAttempt | None:
    intro = _CULPRIT_INTRO.match(prompt)
    if intro is None:
        return None
    people = _list(intro.group("people"))
    count = _declared_order_count(intro.group("count"))
    if count is None or not (2 <= len(people) <= 8):
        return None
    if len({person.casefold() for person in people}) != len(people):
        return None

    tail = _CULPRIT_TAIL.fullmatch(prompt[intro.end() :])
    if tail is None or not _same_word(intro.group("object"), tail.group("object")):
        return None
    body = tail.group("body")
    entries: list[str] = []
    cursor = 0
    while cursor < len(body):
        entry = _CULPRIT_ENTRY.match(body, cursor)
        if entry is None or int(entry.group("index")) != len(entries) + 1:
            return None
        entries.append(entry.group("text").strip())
        cursor = entry.end()
    if len(entries) != count:
        return None

    people_lookup = {person.casefold(): person for person in people}
    statements: list[tuple[str, str]] = []
    for text in entries:
        direct = _CULPRIT_DIRECT.fullmatch(text)
        negative = _CULPRIT_NEGATIVE.fullmatch(text)
        if (direct is None) == (negative is None):
            return None
        match = direct if direct is not None else negative
        assert match is not None
        person = people_lookup.get(match.group("name").casefold())
        if person is None:
            return None
        statements.append(("eq" if direct is not None else "neq", person))

    witnesses: list[str] = []
    for candidate in people:
        true_count = sum(
            candidate.casefold() == person.casefold()
            if operation == "eq"
            else candidate.casefold() != person.casefold()
            for operation, person in statements
        )
        if true_count == 1:
            witnesses.append(candidate)
    if len(witnesses) != 1:
        return None
    return _attempt(
        render_logic_assignments((("culprit", witnesses[0]),)),
        Category.LOGIC,
        (
            f"{len(statements)} numbered statements fully parsed",
            f"all {len(people)} declared culprits exhaustively truth-tabled",
        ),
        "Exactly one declared culprit makes exactly one parsed statement true.",
    )


# ---------------------------------------------------------------------------
# Exact, structurally verified Python repairs


def _single_function(prompt: str) -> ast.FunctionDef | None:
    if len(re.findall(r"\bdef\s+[A-Za-z_]\w*\s*\(", prompt)) != 1:
        return None
    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", prompt, flags=re.IGNORECASE | re.DOTALL)
    candidates = [fences[0].strip()] if len(fences) == 1 else []
    if not fences:
        start = re.search(r"\bdef\s+[A-Za-z_]\w*\s*\(", prompt)
        if start:
            remainder = prompt[start.start() :]
            lines = remainder.splitlines()
            # Unfenced snippets in natural-language debugging prompts are
            # commonly followed by an unindented instruction (for example,
            # "Find the bug").  Admit only the one indented function block;
            # never feed subsequent prose or top-level code to ``ast.parse``.
            block = [lines[0].rstrip()]
            tail_start: int | None = None
            for line_number, line in enumerate(lines[1:], 1):
                if line.strip() and not line[:1].isspace():
                    tail_start = line_number
                    break
                block.append(line.rstrip())
            tail = "\n".join(lines[tail_start:]).strip() if tail_start is not None else ""
            try:
                # A parseable top-level tail is code, not an ordinary repair
                # instruction.  Fail closed instead of silently discarding it.
                if tail:
                    ast.parse(tail)
            except SyntaxError:
                candidates.append("\n".join(block).strip())
            else:
                if not tail:
                    candidates.append("\n".join(block).strip())
    for source in candidates:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
            function = tree.body[0]
            if not function.decorator_list and not function.args.defaults and not function.args.kw_defaults:
                return function

    inline = re.search(
        r"\bdef\s+(?P<name>[A-Za-z_]\w*)\s*\(\s*(?P<arg>[A-Za-z_]\w*)\s*\)\s*:\s*"
        r"return\s+(?P=arg)\s*\[\s*0\s*\](?=\s*(?:\.|Find\b|$))",
        prompt,
        flags=re.IGNORECASE,
    )
    if inline:
        tree = ast.parse(f"def {inline.group('name')}({inline.group('arg')}):\n    return {inline.group('arg')}[0]")
        return tree.body[0] if isinstance(tree.body[0], ast.FunctionDef) else None
    return None


def _simple_signature(function: ast.FunctionDef, count: int) -> list[str] | None:
    args = function.args
    if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or len(args.args) != count:
        return None
    names = [arg.arg for arg in args.args]
    return names if all(re.fullmatch(r"[A-Za-z_]\w*", name) for name in names) else None


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _compile_and_check(source: str, function_name: str, cases: tuple[tuple[tuple[object, ...], object], ...]) -> bool:
    try:
        code = compile(source, "<deterministic-repair>", "exec")
        namespace: dict[str, object] = {}
        exec(
            code,
            {
                "__builtins__": {
                    "abs": abs,
                    "int": int,
                    "len": len,
                    "max": max,
                    "min": min,
                    "range": range,
                    "sum": sum,
                }
            },
            namespace,
        )
        function = namespace.get(function_name)
        if not callable(function):
            return False
        return all(function(*args) == expected for args, expected in cases)
    except Exception:
        return False


def _aggregation_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    names = _simple_signature(function, 1)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    arg = names[0]
    value = function.body[0].value
    if not (
        isinstance(value, ast.Subscript)
        and _is_name(value.value, arg)
        and isinstance(value.slice, ast.Constant)
        and value.slice.value == 0
    ):
        return None
    patterns = {
        "max": r"(?:should|must|needs?\s+to)\s+return\s+the\s+(?:max|maximum|largest)\b",
        "min": r"(?:should|must|needs?\s+to)\s+return\s+the\s+(?:min|minimum|smallest)\b",
        "sum": r"(?:should|must|needs?\s+to)\s+return\s+the\s+(?:sum|total)\b",
        "len": r"(?:should|must|needs?\s+to)\s+return\s+the\s+(?:length|number\s+of\s+items)\b",
    }
    operations = [op for op, pattern in patterns.items() if re.search(pattern, prompt, re.IGNORECASE)]
    if len(operations) != 1:
        return None
    operation = operations[0]
    specification = re.split(r"\bdef\s+", prompt, maxsplit=1, flags=re.IGNORECASE)[0]
    broad_cues = {
        "max": r"\b(?:max|maximum|largest)\b",
        "min": r"\b(?:min|minimum|smallest)\b",
        "sum": r"\b(?:sum|total)\b",
        "len": r"\b(?:length|number\s+of\s+items)\b",
    }
    mentioned = [op for op, pattern in broad_cues.items() if re.search(pattern, specification, re.IGNORECASE)]
    if mentioned != [operation]:
        return None
    if operation in {"max", "min"} and re.search(r"\bempty\b", prompt, re.IGNORECASE):
        return None
    source = f"def {function.name}({arg}):\n    return {operation}({arg})"
    cases_by_op = {
        "max": ((([3, 1, 2],), 3), (([-5, -1, -3],), -1)),
        "min": ((([3, 1, 2],), 1), (([-5, -1, -3],), -5)),
        "sum": ((([3, 1, 2],), 6), (([],), 0)),
        "len": ((([3, 1, 2],), 3), (([],), 0)),
    }
    return (source, f"first-element-to-{operation}") if _compile_and_check(source, function.name, cases_by_op[operation]) else None


def _even_filter_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    if re.search(r"\breturns?\s+only\s+even\s+values\b", prompt, re.IGNORECASE) is None:
        return None
    names = _simple_signature(function, 1)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    returned = function.body[0].value
    if not isinstance(returned, ast.ListComp) or len(returned.generators) != 1:
        return None
    generator = returned.generators[0]
    if generator.is_async or len(generator.ifs) != 1 or not isinstance(generator.target, ast.Name):
        return None
    item, arg = generator.target.id, names[0]
    test = generator.ifs[0]
    if not (
        _is_name(generator.iter, arg)
        and _is_name(returned.elt, item)
        and isinstance(test, ast.BinOp)
        and isinstance(test.op, ast.Mod)
        and _is_name(test.left, item)
        and isinstance(test.right, ast.Constant)
        and test.right.value == 2
    ):
        return None
    source = f"def {function.name}({arg}):\n    return [{item} for {item} in {arg} if {item} % 2 == 0]"
    cases = ((([1, 2, 3, 4],), [2, 4]), (([],), []), (([-2, -1, 0],), [-2, 0]))
    return (source, "even-predicate-truthiness") if _compile_and_check(source, function.name, cases) else None


def _empty_average_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    if re.search(r"\bempty\s+list\s+returns?\s+0\s+instead\s+of\s+crashing\b", prompt, re.IGNORECASE) is None:
        return None
    names = _simple_signature(function, 1)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    arg = names[0]
    expected = ast.parse(f"sum({arg}) / len({arg})", mode="eval").body
    if ast.dump(function.body[0].value, include_attributes=False) != ast.dump(expected, include_attributes=False):
        return None
    source = f"def {function.name}({arg}):\n    return sum({arg}) / len({arg}) if {arg} else 0"
    cases = ((([2, 4],), 3), (([],), 0), (([-2, 2],), 0))
    return (source, "empty-average-guard") if _compile_and_check(source, function.name, cases) else None


def _early_return_sum_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    if re.search(r"\bsums?\s+every\s+number\b", prompt, re.IGNORECASE) is None:
        return None
    if re.search(r"\b(?:returning|returns?)\s+0\s+for\s+an?\s+empty\s+list\b", prompt, re.IGNORECASE) is None:
        return None
    names = _simple_signature(function, 1)
    if names is None or len(function.body) != 2:
        return None
    initialization, loop = function.body
    if not (
        isinstance(initialization, ast.Assign)
        and len(initialization.targets) == 1
        and isinstance(initialization.targets[0], ast.Name)
        and isinstance(initialization.value, ast.Constant)
        and initialization.value.value == 0
        and isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and _is_name(loop.iter, names[0])
        and not loop.orelse
        and len(loop.body) == 2
    ):
        return None
    accumulator = initialization.targets[0].id
    item = loop.target.id
    increment, early_return = loop.body
    if not (
        isinstance(increment, ast.AugAssign)
        and _is_name(increment.target, accumulator)
        and isinstance(increment.op, ast.Add)
        and _is_name(increment.value, item)
        and isinstance(early_return, ast.Return)
        and _is_name(early_return.value, accumulator)
    ):
        return None
    source = (
        f"def {function.name}({names[0]}):\n"
        f"    {accumulator} = 0\n"
        f"    for {item} in {names[0]}:\n"
        f"        {accumulator} += {item}\n"
        f"    return {accumulator}"
    )
    cases = ((([1, 2, 3],), 6), (([],), 0), (([-2, 5],), 3))
    return (source, "loop-early-return") if _compile_and_check(source, function.name, cases) else None


def _counter_reset_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    if re.search(r"\bcounts?\s+every\s+occurrence\s+of\s+target\b", prompt, re.IGNORECASE) is None:
        return None
    names = _simple_signature(function, 2)
    if names is None or len(function.body) != 3:
        return None
    initialization, loop, final_return = function.body
    if not (
        isinstance(initialization, ast.Assign)
        and len(initialization.targets) == 1
        and isinstance(initialization.targets[0], ast.Name)
        and isinstance(initialization.value, ast.Constant)
        and initialization.value.value == 0
        and isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and _is_name(loop.iter, names[0])
        and not loop.orelse
        and len(loop.body) == 1
        and isinstance(final_return, ast.Return)
    ):
        return None
    counter = initialization.targets[0].id
    item = loop.target.id
    reset = loop.body[0]
    if not (
        isinstance(reset, ast.Assign)
        and len(reset.targets) == 1
        and _is_name(reset.targets[0], counter)
        and isinstance(reset.value, ast.Call)
        and _is_name(reset.value.func, "int")
        and len(reset.value.args) == 1
        and not reset.value.keywords
        and isinstance(reset.value.args[0], ast.Compare)
        and len(reset.value.args[0].ops) == 1
        and isinstance(reset.value.args[0].ops[0], ast.Eq)
        and len(reset.value.args[0].comparators) == 1
        and _is_name(reset.value.args[0].left, item)
        and _is_name(reset.value.args[0].comparators[0], names[1])
        and _is_name(final_return.value, counter)
    ):
        return None
    source = (
        f"def {function.name}({names[0]}, {names[1]}):\n"
        f"    {counter} = 0\n"
        f"    for {item} in {names[0]}:\n"
        f"        if {item} == {names[1]}:\n"
        f"            {counter} += 1\n"
        f"    return {counter}"
    )
    cases = ((([1, 1, 2, 1], 1), 3), (([], 7), 0), (([2, 3], 1), 0))
    return (source, "counter-reset-to-increment") if _compile_and_check(source, function.name, cases) else None


def _debug_specification(prompt: str) -> str:
    """Return only the prose before the single source function."""

    return re.split(r"\bdef\s+", prompt, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def _has_every_cue(text: str, patterns: tuple[str, ...]) -> bool:
    return all(re.search(pattern, text, re.IGNORECASE) is not None for pattern in patterns)


def _has_extra_contract(specification: str, extra_family_terms: str) -> bool:
    """Reject explicit secondary behavior outside a repairer's small contract."""

    if re.search(r"\b(?:also|additionally|as well as|along with)\b", specification, re.IGNORECASE):
        return True
    return re.search(extra_family_terms, specification, re.IGNORECASE) is not None


def _chunk_tail_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    specification = _debug_specification(prompt)
    if not _has_every_cue(
        specification,
        (
            r"\bsums?\b",
            r"\bconsecutive\s+chunks?\b",
            r"\bpositive\s+(?:chunk\s+)?size\b",
            r"\b(?:include|including|keep|retaining?)\b[^.]*\b(?:final|last)\b[^.]*\b(?:shorter|partial|incomplete)\s+chunk\b",
        ),
    ) or _has_extra_contract(
        specification,
        r"\b(?:non[- ]?positive|zero|negative)\s+(?:chunk\s+)?size\b|\b(?:raise|exception|generator|iterator|in[- ]place)\b",
    ):
        return None

    names = _simple_signature(function, 2)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    values, size = names
    returned = function.body[0].value
    if not isinstance(returned, ast.ListComp) or len(returned.generators) != 1:
        return None
    generator = returned.generators[0]
    if generator.is_async or generator.ifs or not isinstance(generator.target, ast.Name):
        return None
    index = generator.target.id
    expected_element = ast.parse(f"sum({values}[{index}:{index} + {size}])", mode="eval").body
    expected_range = ast.parse(f"range(0, len({values}) - {size}, {size})", mode="eval").body
    if (
        ast.dump(returned.elt, include_attributes=False) != ast.dump(expected_element, include_attributes=False)
        or ast.dump(generator.iter, include_attributes=False) != ast.dump(expected_range, include_attributes=False)
    ):
        return None

    source = (
        f"def {function.name}({values}, {size}):\n"
        f"    return [sum({values}[{index}:{index} + {size}]) for {index} in range(0, len({values}), {size})]"
    )
    cases = (
        (([1, 2, 3, 4, 5], 2), [3, 7, 5]),
        (([], 3), []),
        (([4], 2), [4]),
        (([1, 2, 3, 4], 4), [10]),
        (([1, -1, 2, -2, 5], 2), [0, 0, 5]),
        (([1, 2, 3], 1), [1, 2, 3]),
    )
    return (source, "chunk-range-dropped-tail") if _compile_and_check(source, function.name, cases) else None


def _nearest_zero_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    specification = _debug_specification(prompt)
    if not _has_every_cue(
        specification,
        (
            r"\bnon[- ]?empty\b[^.]*\b(?:list|sequence|collection)\b",
            r"\b(?:nearest|closest)\s+(?:to\s+)?zero\b",
            r"\b(?:prefer|choose|select|return)\b[^.]*\bpositive\b[^.]*\b(?:equal[- ]distance|equal\s+distance|tie)\b|\b(?:equal[- ]distance|equal\s+distance|tie)\b[^.]*\bpositive\b",
        ),
    ) or _has_extra_contract(
        specification,
        r"(?<!non-)(?<!non )\bempty\s+(?:list|sequence|collection)\b|\b(?:index|position|all\s+(?:values|numbers))\b",
    ):
        return None

    names = _simple_signature(function, 1)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    values = names[0]
    expected_bug = ast.parse(f"min({values})", mode="eval").body
    if ast.dump(function.body[0].value, include_attributes=False) != ast.dump(expected_bug, include_attributes=False):
        return None

    source = (
        f"def {function.name}({values}):\n"
        f"    return min({values}, key=lambda value: (abs(value), -value))"
    )
    cases = (
        (([-5, -2, 3],), -2),
        (([-4, 4],), 4),
        (([0, 8],), 0),
        (([-7],), -7),
        (([-3, 3, -1, 1],), 1),
        (([-0.5, 0.5, 2.0],), 0.5),
    )
    return (source, "nearest-zero-positive-tie") if _compile_and_check(source, function.name, cases) else None


def _fresh_name(stem: str, reserved: set[str]) -> str:
    candidate = stem
    while candidate in reserved:
        candidate = f"_{candidate}"
    reserved.add(candidate)
    return candidate


def _interleave_remainder_repair(prompt: str, function: ast.FunctionDef) -> tuple[str, str] | None:
    specification = _debug_specification(prompt)
    if not _has_every_cue(
        specification,
        (
            r"\b(?:alternate|interleave)\b[^.]*\b(?:elements?|items?|values?)\b[^.]*\b(?:two|2)\s+(?:lists?|sequences?|collections?)\b",
            r"\b(?:append|include|keep|preserve|retain)\b[^.]*\b(?:any\s+)?(?:leftovers?|remainders?|remaining\s+(?:elements?|items?|values?))\b[^.]*\b(?:longer|unequal)\b",
        ),
    ) or _has_extra_contract(
        specification,
        r"\b(?:fill|pad|in[- ]place|tuple|generator|iterator|sort)\b",
    ):
        return None

    names = _simple_signature(function, 2)
    if names is None or len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return None
    left, right = names
    returned = function.body[0].value
    if not isinstance(returned, ast.ListComp) or len(returned.generators) != 2:
        return None
    outer, inner = returned.generators
    if (
        outer.is_async
        or inner.is_async
        or outer.ifs
        or inner.ifs
        or not isinstance(outer.target, ast.Name)
        or not isinstance(inner.target, ast.Name)
    ):
        return None
    pair, item = outer.target.id, inner.target.id
    expected_zip = ast.parse(f"zip({left}, {right})", mode="eval").body
    if (
        ast.dump(outer.iter, include_attributes=False) != ast.dump(expected_zip, include_attributes=False)
        or not _is_name(inner.iter, pair)
        or not _is_name(returned.elt, item)
    ):
        return None

    reserved = {left, right}
    result = _fresh_name("result", reserved)
    index = _fresh_name("index", reserved)
    source = (
        f"def {function.name}({left}, {right}):\n"
        f"    {result} = []\n"
        f"    for {index} in range(max(len({left}), len({right}))):\n"
        f"        if {index} < len({left}):\n"
        f"            {result}.append({left}[{index}])\n"
        f"        if {index} < len({right}):\n"
        f"            {result}.append({right}[{index}])\n"
        f"    return {result}"
    )
    cases = (
        (([1, 2], ["a", "b"]), [1, "a", 2, "b"]),
        (([1, 2, 3], ["x"]), [1, "x", 2, 3]),
        (([], [4, 5]), [4, 5]),
        (([1], []), [1]),
        (([1, 2], ["x", "y", "z"]), [1, "x", 2, "y", "z"]),
        (([], []), []),
    )
    return (source, "zip-truncated-remainder") if _compile_and_check(source, function.name, cases) else None


def _code_debug(prompt: str) -> DeterministicAttempt | None:
    function = _single_function(prompt)
    if function is None:
        return None
    repairers: tuple[Callable[[str, ast.FunctionDef], tuple[str, str] | None], ...] = (
        _aggregation_repair,
        _even_filter_repair,
        _empty_average_repair,
        _early_return_sum_repair,
        _counter_reset_repair,
        _chunk_tail_repair,
        _nearest_zero_repair,
        _interleave_remainder_repair,
    )
    repairs = [repair for repairer in repairers if (repair := repairer(prompt, function)) is not None]
    if len(repairs) != 1:
        return None
    source, rule = repairs[0]
    try:
        ast.parse(source)
    except SyntaxError:
        return None
    if rule.startswith("first-element-to-"):
        operation = rule.removeprefix("first-element-to-")
        explanation = (
            f"The bug uses only the first element; the fix applies {operation} "
            "to the complete input."
        )
    else:
        explanations = {
            "even-predicate-truthiness": (
                "The old predicate kept nonzero remainders; the fix explicitly keeps values divisible by two."
            ),
            "empty-average-guard": (
                "The old code divided by zero for an empty input; the fix returns zero for that case."
            ),
            "loop-early-return": (
                "The return was inside the loop and stopped after one item; the fix returns after processing all items."
            ),
            "counter-reset-to-increment": (
                "The counter was reset on every match check; the fix increments it for each matching item."
            ),
            "chunk-range-dropped-tail": (
                "The range stopped before the final chunk; the fix starts chunks through the end of the input."
            ),
            "nearest-zero-positive-tie": (
                "Plain minimum compares signed values; the fix ranks by absolute distance and then prefers the positive value."
            ),
            "zip-truncated-remainder": (
                "Zip stops at the shorter input; the fix alternates by index and preserves the longer input's remainder."
            ),
        }
        explanation = explanations[rule]
    return _attempt(
        f"```python\n# Bug: {explanation}\n{source}\n```",
        Category.DEBUG,
        (f"exact AST repair rule: {rule}", "compiled candidate passed rule-specific edge cases"),
        "The source shape and requested behavior matched one verified repair rule.",
    )


def solve_deterministic(prompt: str) -> DeterministicAttempt | None:
    """Return a certified local answer for a recognized prompt, else ``None``."""

    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
        return None
    # Position puzzles often contain no generic "constraint" keyword and are
    # therefore intentionally recognized by their complete closed grammar
    # before the coarse category classifier is consulted.
    processed = _processed_order(prompt)
    if processed is not None:
        return processed
    ordered = _ordered_positions(prompt)
    if ordered is not None:
        return ordered
    category = classify_prompt(prompt).category
    if category is Category.MATH:
        candidates = (_discount_tax(prompt), _recipe_cost(prompt), _floor_cost(prompt), _inventory(prompt))
    elif category is Category.LOGIC:
        candidates = (
            _bijection(prompt),
            _choice_bijection(prompt),
            _truth_count_holder(prompt),
            _exactly_one_true_culprit(prompt),
        )
    elif category is Category.DEBUG:
        candidates = (_code_debug(prompt),)
    else:
        return None
    proven = [candidate for candidate in candidates if candidate is not None]
    return proven[0] if len(proven) == 1 else None


# The ``try_`` spelling reads naturally at router call sites.
try_deterministic = solve_deterministic


__all__ = ["DeterministicAttempt", "solve_deterministic", "try_deterministic"]

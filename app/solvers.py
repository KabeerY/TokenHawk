"""Small, deterministic solver kernels for locally verifiable tasks.

These APIs deliberately accept declarative data rather than natural language.  A
model may formalize a task into one of these programs, but the executor never
uses ``eval``/``exec`` and never imports code named by a program.

Arithmetic mapping schema::

    {
      "inputs": {"stock": {"value": "2400", "unit": "units"}},
      "steps": [
        {"name": "sold", "op": "percent_of",
         "args": [{"ref": "stock"}, "37"]},
        {"name": "left", "op": "subtract",
         "args": [{"ref": "stock"}, {"ref": "sold"}]}
      ],
      "result": "left"
    }

CSP mapping schema::

    {
      "domains": {"sam": ["cat", "dog"], "jo": ["cat", "dog"]},
      "constraints": [
        {"op": "all_different",
         "args": [{"var": "sam"}, {"var": "jo"}]},
        {"op": "eq",
         "args": [{"var": "jo"}, {"value": "dog"}]}
      ]
    }

The schemas are intentionally boring JSON-compatible structures.  They are
formalizer targets, not prompt parsers and not a collection of task answers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import (
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    InvalidOperation,
    ROUND_CEILING,
    ROUND_HALF_UP,
    localcontext,
)
from enum import Enum
import re
from types import MappingProxyType
from typing import TypeAlias


class SolverError(ValueError):
    """Base class for malformed or unsatisfiable-to-execute programs."""


class SolverLimitExceeded(SolverError):
    """Raised before a configured deterministic work bound is crossed."""


class ArithmeticProgramError(SolverError):
    """Raised when an arithmetic program is invalid."""


class CSPProgramError(SolverError):
    """Raised when a finite-domain CSP is invalid."""


class CSPStateLimitExceeded(SolverLimitExceeded):
    """Raised when search cannot be completed within its state budget."""


_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}\Z")
_ARITHMETIC_OPS = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "percent_of",
        "remaining_after_percent",
        "ceil_divide",
        "quantize",
    }
)
_CSP_OPS = frozenset(
    {"all_different", "eq", "neq", "before", "immediately_before"}
)
_MAX_DECIMAL_DIGITS = 512
_MAX_ABS_ADJUSTED_EXPONENT = 4096
_MAX_UNIT_LENGTH = 64
_MAX_CSP_TEXT_LENGTH = 512


def _validated_name(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _NAME_RE.fullmatch(value) is None:
        raise SolverError(
            f"{field} must match [A-Za-z_][A-Za-z0-9_-] and be at most 64 characters"
        )
    return value


def _strict_keys(
    value: Mapping[object, object],
    *,
    allowed: frozenset[str],
    required: frozenset[str],
    field: str,
) -> None:
    keys = set(value)
    if not all(isinstance(key, str) for key in keys):
        raise SolverError(f"{field} keys must be strings")
    missing = required - keys
    extra = keys - allowed
    if missing:
        raise SolverError(f"{field} is missing: {', '.join(sorted(missing))}")
    if extra:
        raise SolverError(f"{field} has unsupported fields: {', '.join(sorted(extra))}")


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _to_decimal(value: object, *, field: str) -> Decimal:
    """Parse a finite bounded Decimal without accepting binary floats."""

    if isinstance(value, bool) or isinstance(value, float):
        raise ArithmeticProgramError(f"{field} must use an integer or decimal string")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        if len(value) > _MAX_DECIMAL_DIGITS + 32:
            raise ArithmeticProgramError(f"{field} decimal literal is too long")
        try:
            number = Decimal(value)
        except DecimalException as exc:
            raise ArithmeticProgramError(f"{field} is not a decimal") from exc
    else:
        raise ArithmeticProgramError(f"{field} must use an integer or decimal string")

    if not number.is_finite():
        raise ArithmeticProgramError(f"{field} must be finite")
    digits = number.as_tuple().digits
    if len(digits) > _MAX_DECIMAL_DIGITS:
        raise ArithmeticProgramError(f"{field} has too many digits")
    if number != 0 and abs(number.adjusted()) > _MAX_ABS_ADJUSTED_EXPONENT:
        raise ArithmeticProgramError(f"{field} exponent is outside the safe range")
    return number


def _validated_unit(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ArithmeticProgramError(f"{field} must be a non-empty string or null")
    if len(value) > _MAX_UNIT_LENGTH or any(ord(char) < 32 for char in value):
        raise ArithmeticProgramError(f"{field} is invalid")
    return value


@dataclass(frozen=True, slots=True)
class Quantity:
    """A finite decimal value and its optional display/validation unit."""

    value: Decimal
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class ArithmeticRef:
    """Reference to an input or an earlier arithmetic step."""

    name: str


ArithmeticLiteral: TypeAlias = Decimal | int | str
ArithmeticOperand: TypeAlias = ArithmeticRef | ArithmeticLiteral


@dataclass(frozen=True, slots=True)
class ArithmeticStep:
    name: str
    op: str
    args: tuple[ArithmeticOperand, ...]
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class ArithmeticProgram:
    inputs: Mapping[str, Quantity]
    steps: tuple[ArithmeticStep, ...]
    result: ArithmeticRef


@dataclass(frozen=True, slots=True)
class ArithmeticTraceEntry:
    name: str
    op: str
    args: tuple[Quantity, ...]
    output: Quantity


@dataclass(frozen=True, slots=True)
class ArithmeticSolution:
    value: Decimal
    unit: str | None
    trace: tuple[ArithmeticTraceEntry, ...]
    values: Mapping[str, Quantity]


def _parse_quantity(value: object, *, field: str) -> Quantity:
    if isinstance(value, Quantity):
        return Quantity(
            _to_decimal(value.value, field=f"{field}.value"),
            _validated_unit(value.unit, field=f"{field}.unit"),
        )
    if isinstance(value, Mapping):
        _strict_keys(
            value,
            allowed=frozenset({"value", "unit"}),
            required=frozenset({"value"}),
            field=field,
        )
        return Quantity(
            _to_decimal(value["value"], field=f"{field}.value"),
            _validated_unit(value.get("unit"), field=f"{field}.unit"),
        )
    return Quantity(_to_decimal(value, field=field))


def _parse_arithmetic_operand(value: object, *, field: str) -> ArithmeticOperand:
    if isinstance(value, ArithmeticRef):
        return ArithmeticRef(_validated_name(value.name, field=f"{field}.ref"))
    if isinstance(value, Mapping):
        _strict_keys(
            value,
            allowed=frozenset({"ref"}),
            required=frozenset({"ref"}),
            field=field,
        )
        return ArithmeticRef(_validated_name(value["ref"], field=f"{field}.ref"))
    return _to_decimal(value, field=field)


def _coerce_arithmetic_program(
    raw: ArithmeticProgram | Mapping[str, object],
) -> ArithmeticProgram:
    if isinstance(raw, ArithmeticProgram):
        raw_inputs: object = raw.inputs
        raw_steps: object = raw.steps
        raw_result: object = raw.result
    elif isinstance(raw, Mapping):
        _strict_keys(
            raw,
            allowed=frozenset({"inputs", "steps", "result"}),
            required=frozenset({"inputs", "steps", "result"}),
            field="program",
        )
        raw_inputs = raw["inputs"]
        raw_steps = raw["steps"]
        raw_result = raw["result"]
    else:
        raise ArithmeticProgramError("program must be an ArithmeticProgram or mapping")

    if not isinstance(raw_inputs, Mapping):
        raise ArithmeticProgramError("program.inputs must be a mapping")
    inputs: dict[str, Quantity] = {}
    for raw_name, raw_quantity in raw_inputs.items():
        name = _validated_name(raw_name, field="input name")
        if name in inputs:
            raise ArithmeticProgramError(f"duplicate input: {name}")
        inputs[name] = _parse_quantity(raw_quantity, field=f"inputs.{name}")

    if not _is_sequence(raw_steps):
        raise ArithmeticProgramError("program.steps must be a sequence")
    steps: list[ArithmeticStep] = []
    for index, raw_step in enumerate(raw_steps):
        field = f"steps[{index}]"
        if isinstance(raw_step, ArithmeticStep):
            name = _validated_name(raw_step.name, field=f"{field}.name")
            op = raw_step.op
            raw_args: object = raw_step.args
            unit = _validated_unit(raw_step.unit, field=f"{field}.unit")
        elif isinstance(raw_step, Mapping):
            _strict_keys(
                raw_step,
                allowed=frozenset({"name", "op", "args", "unit"}),
                required=frozenset({"name", "op", "args"}),
                field=field,
            )
            name = _validated_name(raw_step["name"], field=f"{field}.name")
            op = raw_step["op"]
            raw_args = raw_step["args"]
            unit = _validated_unit(raw_step.get("unit"), field=f"{field}.unit")
        else:
            raise ArithmeticProgramError(f"{field} must be a mapping or ArithmeticStep")
        if not isinstance(op, str) or op not in _ARITHMETIC_OPS:
            raise ArithmeticProgramError(f"{field}.op is not supported")
        if not _is_sequence(raw_args):
            raise ArithmeticProgramError(f"{field}.args must be a sequence")
        args = tuple(
            _parse_arithmetic_operand(arg, field=f"{field}.args[{arg_index}]")
            for arg_index, arg in enumerate(raw_args)
        )
        steps.append(ArithmeticStep(name=name, op=op, args=args, unit=unit))

    if isinstance(raw_result, ArithmeticRef):
        result = ArithmeticRef(
            _validated_name(raw_result.name, field="program.result")
        )
    elif isinstance(raw_result, Mapping):
        parsed = _parse_arithmetic_operand(raw_result, field="program.result")
        if not isinstance(parsed, ArithmeticRef):
            raise ArithmeticProgramError("program.result must be a reference")
        result = parsed
    else:
        result = ArithmeticRef(_validated_name(raw_result, field="program.result"))

    return ArithmeticProgram(MappingProxyType(inputs), tuple(steps), result)


def _require_arity(step: ArithmeticStep, *, minimum: int, maximum: int) -> None:
    if not minimum <= len(step.args) <= maximum:
        expected = str(minimum) if minimum == maximum else f"{minimum}..{maximum}"
        raise ArithmeticProgramError(
            f"step {step.name!r} operation {step.op!r} requires {expected} arguments"
        )


def _same_units(args: Sequence[Quantity], *, step: ArithmeticStep) -> str | None:
    units = {arg.unit for arg in args}
    if len(units) != 1:
        raise ArithmeticProgramError(
            f"step {step.name!r} cannot {step.op} quantities with different units"
        )
    return args[0].unit


def _divide_unit(numerator: Quantity, denominator: Quantity) -> str | None:
    if denominator.unit is None:
        return numerator.unit
    if numerator.unit == denominator.unit:
        return None
    return None


def _execute_arithmetic_step(
    step: ArithmeticStep,
    args: tuple[Quantity, ...],
) -> Quantity:
    op = step.op
    inferred_unit: str | None

    if op == "add":
        _require_arity(step, minimum=2, maximum=16)
        inferred_unit = _same_units(args, step=step)
        value = sum((arg.value for arg in args), Decimal(0))
    elif op == "subtract":
        _require_arity(step, minimum=2, maximum=2)
        inferred_unit = _same_units(args, step=step)
        value = args[0].value - args[1].value
    elif op == "multiply":
        _require_arity(step, minimum=2, maximum=16)
        valued_units = {arg.unit for arg in args if arg.unit is not None}
        if len(valued_units) > 1 or sum(arg.unit is not None for arg in args) > 1:
            if step.unit is None:
                raise ArithmeticProgramError(
                    f"step {step.name!r} requires an explicit unit for dimensional multiplication"
                )
            inferred_unit = None
        else:
            inferred_unit = next(iter(valued_units), None)
        value = Decimal(1)
        for arg in args:
            value *= arg.value
    elif op == "divide":
        _require_arity(step, minimum=2, maximum=2)
        if args[1].value == 0:
            raise ArithmeticProgramError(f"step {step.name!r} divides by zero")
        if (
            args[1].unit is not None
            and args[0].unit != args[1].unit
            and step.unit is None
        ):
            raise ArithmeticProgramError(
                f"step {step.name!r} requires an explicit unit for dimensional division"
            )
        inferred_unit = _divide_unit(args[0], args[1])
        value = args[0].value / args[1].value
    elif op in {"percent_of", "remaining_after_percent"}:
        _require_arity(step, minimum=2, maximum=2)
        if args[1].unit is not None:
            raise ArithmeticProgramError(
                f"step {step.name!r} percentage must be dimensionless"
            )
        inferred_unit = args[0].unit
        portion = args[0].value * args[1].value / Decimal(100)
        value = portion if op == "percent_of" else args[0].value - portion
    elif op == "ceil_divide":
        _require_arity(step, minimum=2, maximum=2)
        if args[1].value == 0:
            raise ArithmeticProgramError(f"step {step.name!r} divides by zero")
        if (
            args[1].unit is not None
            and args[0].unit != args[1].unit
            and step.unit is None
        ):
            raise ArithmeticProgramError(
                f"step {step.name!r} requires an explicit unit for dimensional division"
            )
        inferred_unit = _divide_unit(args[0], args[1])
        value = (args[0].value / args[1].value).to_integral_value(
            rounding=ROUND_CEILING
        )
    else:  # quantize; the whitelist check makes this exhaustive.
        _require_arity(step, minimum=2, maximum=2)
        if args[1].unit not in (None, args[0].unit):
            raise ArithmeticProgramError(
                f"step {step.name!r} quantizer has an incompatible unit"
            )
        if args[1].value <= 0:
            raise ArithmeticProgramError(
                f"step {step.name!r} quantizer must be greater than zero"
            )
        inferred_unit = args[0].unit
        value = args[0].value.quantize(args[1].value, rounding=ROUND_HALF_UP)

    output = Quantity(value, step.unit if step.unit is not None else inferred_unit)
    # Reapply all literal safety bounds after arithmetic as well.
    _to_decimal(output.value, field=f"step {step.name}.output")
    return output


def solve_arithmetic(
    raw: ArithmeticProgram | Mapping[str, object],
    *,
    max_steps: int = 64,
    max_values: int = 128,
    precision: int = 64,
) -> ArithmeticSolution:
    """Validate and execute a bounded decimal arithmetic program.

    References must point to an input or an earlier step.  Step names cannot
    shadow inputs or earlier results.  This rejects cycles and forward
    references before any arithmetic is performed.
    """

    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ArithmeticProgramError("max_steps must be a non-negative integer")
    if isinstance(max_values, bool) or not isinstance(max_values, int) or max_values < 1:
        raise ArithmeticProgramError("max_values must be a positive integer")
    if (
        isinstance(precision, bool)
        or not isinstance(precision, int)
        or not 16 <= precision <= 512
    ):
        raise ArithmeticProgramError("precision must be an integer from 16 through 512")

    try:
        program = _coerce_arithmetic_program(raw)
    except ArithmeticProgramError:
        raise
    except SolverError as exc:
        # Shared schema helpers do not know which declarative language called
        # them; preserve a domain-specific public exception at this boundary.
        raise ArithmeticProgramError(str(exc)) from exc
    if len(program.steps) > max_steps:
        raise SolverLimitExceeded(
            f"arithmetic program has {len(program.steps)} steps; limit is {max_steps}"
        )
    if len(program.inputs) + len(program.steps) > max_values:
        raise SolverLimitExceeded("arithmetic value limit exceeded")

    values = dict(program.inputs)
    known = set(values)
    for step in program.steps:
        if step.name in known:
            raise ArithmeticProgramError(f"duplicate arithmetic name: {step.name}")
        for arg in step.args:
            if isinstance(arg, ArithmeticRef) and arg.name not in known:
                raise ArithmeticProgramError(
                    f"step {step.name!r} references unknown or future value {arg.name!r}"
                )
        known.add(step.name)
    if program.result.name not in known:
        raise ArithmeticProgramError(
            f"result references unknown value {program.result.name!r}"
        )

    trace: list[ArithmeticTraceEntry] = []
    context = Context(prec=precision)
    with localcontext(context):
        for step in program.steps:
            args = tuple(
                values[arg.name]
                if isinstance(arg, ArithmeticRef)
                else Quantity(_to_decimal(arg, field=f"step {step.name}.literal"))
                for arg in step.args
            )
            try:
                output = _execute_arithmetic_step(step, args)
            except (DivisionByZero, InvalidOperation, DecimalException) as exc:
                raise ArithmeticProgramError(
                    f"step {step.name!r} could not be evaluated"
                ) from exc
            values[step.name] = output
            trace.append(ArithmeticTraceEntry(step.name, step.op, args, output))

    result = values[program.result.name]
    return ArithmeticSolution(
        value=result.value,
        unit=result.unit,
        trace=tuple(trace),
        values=MappingProxyType(values.copy()),
    )


CSPValue: TypeAlias = str | int


@dataclass(frozen=True, slots=True)
class CSPVar:
    name: str


@dataclass(frozen=True, slots=True)
class CSPLiteral:
    value: CSPValue


CSPOperand: TypeAlias = CSPVar | CSPLiteral


@dataclass(frozen=True, slots=True)
class CSPConstraint:
    op: str
    args: tuple[CSPOperand, ...]


@dataclass(frozen=True, slots=True)
class CSPProgram:
    domains: Mapping[str, tuple[CSPValue, ...]]
    constraints: tuple[CSPConstraint, ...] = ()
    order: tuple[CSPValue, ...] | None = None


class CSPStatus(str, Enum):
    ZERO = "zero"
    UNIQUE = "unique"
    MULTIPLE = "multiple"


@dataclass(frozen=True, slots=True)
class CSPSolution:
    status: CSPStatus
    solutions: tuple[Mapping[str, CSPValue], ...]
    states_explored: int
    exhaustive: bool


def _parse_csp_value(value: object, *, field: str) -> CSPValue:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise CSPProgramError(f"{field} must be a string or integer")
    if isinstance(value, str):
        if not value or len(value) > _MAX_CSP_TEXT_LENGTH:
            raise CSPProgramError(f"{field} string is empty or too long")
        if any(ord(char) < 32 for char in value):
            raise CSPProgramError(f"{field} contains control characters")
    return value


def _parse_csp_operand(value: object, *, field: str) -> CSPOperand:
    if isinstance(value, CSPVar):
        return CSPVar(_validated_name(value.name, field=f"{field}.var"))
    if isinstance(value, CSPLiteral):
        return CSPLiteral(_parse_csp_value(value.value, field=f"{field}.value"))
    if not isinstance(value, Mapping):
        raise CSPProgramError(f"{field} must be an explicit var or value mapping")
    keys = set(value)
    if keys == {"var"}:
        return CSPVar(_validated_name(value["var"], field=f"{field}.var"))
    if keys == {"value"}:
        return CSPLiteral(_parse_csp_value(value["value"], field=f"{field}.value"))
    raise CSPProgramError(f"{field} must contain exactly one of var or value")


def _coerce_csp_program(raw: CSPProgram | Mapping[str, object]) -> CSPProgram:
    if isinstance(raw, CSPProgram):
        raw_domains: object = raw.domains
        raw_constraints: object = raw.constraints
        raw_order: object = raw.order
    elif isinstance(raw, Mapping):
        _strict_keys(
            raw,
            allowed=frozenset({"domains", "constraints", "order"}),
            required=frozenset({"domains"}),
            field="program",
        )
        raw_domains = raw["domains"]
        raw_constraints = raw.get("constraints", ())
        raw_order = raw.get("order")
    else:
        raise CSPProgramError("program must be a CSPProgram or mapping")

    if not isinstance(raw_domains, Mapping) or not raw_domains:
        raise CSPProgramError("program.domains must be a non-empty mapping")
    domains: dict[str, tuple[CSPValue, ...]] = {}
    for raw_name, raw_domain in raw_domains.items():
        name = _validated_name(raw_name, field="variable name")
        if not _is_sequence(raw_domain):
            raise CSPProgramError(f"domain {name!r} must be a sequence")
        values = tuple(
            _parse_csp_value(value, field=f"domains.{name}[{index}]")
            for index, value in enumerate(raw_domain)
        )
        if len(set(values)) != len(values):
            raise CSPProgramError(f"domain {name!r} contains duplicate values")
        domains[name] = values

    if not _is_sequence(raw_constraints):
        raise CSPProgramError("program.constraints must be a sequence")
    constraints: list[CSPConstraint] = []
    for index, raw_constraint in enumerate(raw_constraints):
        field = f"constraints[{index}]"
        if isinstance(raw_constraint, CSPConstraint):
            op = raw_constraint.op
            raw_args: object = raw_constraint.args
        elif isinstance(raw_constraint, Mapping):
            _strict_keys(
                raw_constraint,
                allowed=frozenset({"op", "args"}),
                required=frozenset({"op", "args"}),
                field=field,
            )
            op = raw_constraint["op"]
            raw_args = raw_constraint["args"]
        else:
            raise CSPProgramError(f"{field} must be a mapping or CSPConstraint")
        if not isinstance(op, str) or op not in _CSP_OPS:
            raise CSPProgramError(f"{field}.op is not supported")
        if not _is_sequence(raw_args):
            raise CSPProgramError(f"{field}.args must be a sequence")
        args = tuple(
            _parse_csp_operand(arg, field=f"{field}.args[{arg_index}]")
            for arg_index, arg in enumerate(raw_args)
        )
        if op == "all_different":
            if len(args) < 2 or not all(isinstance(arg, CSPVar) for arg in args):
                raise CSPProgramError(
                    f"{field} all_different requires at least two variable arguments"
                )
            if len({arg.name for arg in args if isinstance(arg, CSPVar)}) != len(args):
                raise CSPProgramError(f"{field} repeats a variable")
        elif len(args) != 2:
            raise CSPProgramError(f"{field} operation {op!r} requires two arguments")
        for arg in args:
            if isinstance(arg, CSPVar) and arg.name not in domains:
                raise CSPProgramError(f"{field} references unknown variable {arg.name!r}")
        constraints.append(CSPConstraint(op, args))

    if raw_order is None:
        order = None
    else:
        if not _is_sequence(raw_order):
            raise CSPProgramError("program.order must be a sequence")
        order = tuple(
            _parse_csp_value(value, field=f"order[{index}]")
            for index, value in enumerate(raw_order)
        )
        if not order or len(set(order)) != len(order):
            raise CSPProgramError("program.order must contain unique values")

    has_order_constraint = any(
        constraint.op in {"before", "immediately_before"}
        for constraint in constraints
    )
    if has_order_constraint:
        # Only values reachable through ordering constraints need ranks.  Other
        # variables may legitimately use unrelated categorical domains.
        ordered_values: set[CSPValue] = set()
        for constraint in constraints:
            if constraint.op not in {"before", "immediately_before"}:
                continue
            for arg in constraint.args:
                if isinstance(arg, CSPVar):
                    ordered_values.update(domains[arg.name])
                else:
                    ordered_values.add(arg.value)
        if order is not None:
            missing = ordered_values - set(order)
            if missing:
                raise CSPProgramError(
                    "program.order omits values used by an ordering constraint"
                )
        elif any(not isinstance(value, int) for value in ordered_values):
            raise CSPProgramError(
                "string-valued before constraints require an explicit program.order"
            )

    return CSPProgram(MappingProxyType(domains), tuple(constraints), order)


def _resolved_operand(
    operand: CSPOperand,
    assignment: Mapping[str, CSPValue],
) -> tuple[bool, CSPValue | None]:
    if isinstance(operand, CSPVar):
        if operand.name not in assignment:
            return False, None
        return True, assignment[operand.name]
    return True, operand.value


def _constraint_holds(
    constraint: CSPConstraint,
    assignment: Mapping[str, CSPValue],
    ranks: Mapping[CSPValue, int] | None,
) -> bool:
    if constraint.op == "all_different":
        assigned = [
            assignment[arg.name]
            for arg in constraint.args
            if isinstance(arg, CSPVar) and arg.name in assignment
        ]
        return len(assigned) == len(set(assigned))

    left_known, left = _resolved_operand(constraint.args[0], assignment)
    right_known, right = _resolved_operand(constraint.args[1], assignment)
    if not left_known or not right_known:
        return True
    if constraint.op == "eq":
        return left == right
    if constraint.op == "neq":
        return left != right

    assert left is not None and right is not None
    if ranks is None:
        # Validation ensures all ordered values are integers in this branch.
        assert isinstance(left, int) and isinstance(right, int)
        left_rank, right_rank = left, right
    else:
        left_rank, right_rank = ranks[left], ranks[right]
    if constraint.op == "before":
        return left_rank < right_rank
    return left_rank + 1 == right_rank


def solve_csp(
    raw: CSPProgram | Mapping[str, object],
    *,
    max_states: int = 100_000,
    max_variables: int = 32,
    max_domain_size: int = 64,
    max_constraints: int = 128,
    solution_limit: int = 2,
) -> CSPSolution:
    """Enumerate a bounded finite-domain CSP until zero/unique/multiple is proven.

    ``solutions`` contains all witnesses for zero/unique and the first
    ``solution_limit`` witnesses for multiple.  Multiple search may stop early,
    so ``exhaustive`` is false in that case.  A state-budget exhaustion raises
    rather than pretending an unseen solution does not exist.
    """

    integer_limits = {
        "max_states": (max_states, 1),
        "max_variables": (max_variables, 1),
        "max_domain_size": (max_domain_size, 0),
        "max_constraints": (max_constraints, 0),
        "solution_limit": (solution_limit, 2),
    }
    for name, (value, minimum) in integer_limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise CSPProgramError(f"{name} must be an integer of at least {minimum}")

    try:
        program = _coerce_csp_program(raw)
    except CSPProgramError:
        raise
    except SolverError as exc:
        raise CSPProgramError(str(exc)) from exc
    if len(program.domains) > max_variables:
        raise SolverLimitExceeded("CSP variable limit exceeded")
    if any(len(domain) > max_domain_size for domain in program.domains.values()):
        raise SolverLimitExceeded("CSP domain-size limit exceeded")
    if len(program.constraints) > max_constraints:
        raise SolverLimitExceeded("CSP constraint limit exceeded")

    ranks = (
        None
        if program.order is None
        else MappingProxyType({value: index for index, value in enumerate(program.order)})
    )
    # Minimum-remaining-values ordering is deterministic because insertion order
    # breaks equal-size ties.
    variables = tuple(sorted(program.domains, key=lambda name: len(program.domains[name])))
    assignment: dict[str, CSPValue] = {}
    witnesses: list[Mapping[str, CSPValue]] = []
    states_explored = 0
    stopped_early = False

    def search(index: int) -> None:
        nonlocal states_explored, stopped_early
        if stopped_early:
            return
        if index == len(variables):
            witnesses.append(MappingProxyType(assignment.copy()))
            if len(witnesses) >= solution_limit:
                stopped_early = True
            return

        variable = variables[index]
        for value in program.domains[variable]:
            if states_explored >= max_states:
                raise CSPStateLimitExceeded(
                    f"CSP state limit of {max_states} was exhausted"
                )
            states_explored += 1
            assignment[variable] = value
            if all(
                _constraint_holds(constraint, assignment, ranks)
                for constraint in program.constraints
            ):
                search(index + 1)
            assignment.pop(variable, None)
            if stopped_early:
                return

    search(0)
    if not witnesses:
        status = CSPStatus.ZERO
    elif len(witnesses) == 1:
        status = CSPStatus.UNIQUE
    else:
        status = CSPStatus.MULTIPLE
    return CSPSolution(
        status=status,
        solutions=tuple(witnesses),
        states_explored=states_explored,
        exhaustive=not stopped_early,
    )


__all__ = [
    "ArithmeticProgram",
    "ArithmeticProgramError",
    "ArithmeticRef",
    "ArithmeticSolution",
    "ArithmeticStep",
    "ArithmeticTraceEntry",
    "CSPConstraint",
    "CSPLiteral",
    "CSPProgram",
    "CSPProgramError",
    "CSPSolution",
    "CSPStateLimitExceeded",
    "CSPStatus",
    "CSPVar",
    "Quantity",
    "SolverError",
    "SolverLimitExceeded",
    "solve_arithmetic",
    "solve_csp",
]

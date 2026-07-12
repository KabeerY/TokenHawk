"""Optional calibrated batch-level remote-selection optimizer.

This module is intentionally independent from the production router.  It is an
experiment for the point at which TokenHawk has *calibrated* per-task local and
remote correctness estimates.  The probability calculation is an exact
Poisson-binomial calculation under an independence assumption; it does not
model correlation between task outcomes.

For at most 19 tasks, the default configuration exhaustively considers every
local/remote subset using a meet-in-the-middle probability calculation.  A
deterministic state cap prevents an accidental exponential run.  Larger (or
capped) problems use a conservative greedy fallback that only escalates tasks
whose calibrated remote probability is greater than their local probability.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Iterable, Sequence


MAX_EXACT_TASKS = 19
DEFAULT_MAX_STATES = 1 << MAX_EXACT_TASKS

INDEPENDENCE_NOTE = (
    "Predicted batch probabilities assume independent task-correctness events; "
    "correlation is not modeled and can make the estimate miscalibrated."
)


class OptimizerInputError(ValueError):
    """Raised when estimates or optimization settings are invalid."""


@dataclass(frozen=True, slots=True)
class TaskEstimate:
    """Calibrated local/remote correctness estimates for one task."""

    task_id: str
    category: str
    p_local: float
    q_remote: float
    marginal_token_cost: float


@dataclass(frozen=True, slots=True)
class RemoteSelection:
    """One task selected for remote solving."""

    input_index: int
    task_id: str
    category: str
    p_local: float
    q_remote: float
    marginal_token_cost: float


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Structured result from exact or conservative greedy selection."""

    selected: tuple[RemoteSelection, ...]
    pass_k: int
    task_count: int
    target_pass_probability: float
    baseline_pass_probability: float
    predicted_pass_probability: float
    total_marginal_token_cost: float
    target_met: bool
    algorithm: str
    exact: bool
    states_evaluated: int
    state_cap: int
    correlation_modeled: bool = False
    assumption_note: str = INDEPENDENCE_NOTE

    @property
    def selected_task_ids(self) -> tuple[str, ...]:
        """Selected IDs in original input order."""

        return tuple(item.task_id for item in self.selected)

    @property
    def selected_indices(self) -> tuple[int, ...]:
        """Selected zero-based positions in the estimate sequence."""

        return tuple(item.input_index for item in self.selected)


@dataclass(frozen=True, slots=True)
class _HalfOption:
    mask: int
    cost: float
    selected_count: int
    pmf: tuple[float, ...]
    tail: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Candidate:
    probability: float
    cost: float
    selected_indices: tuple[int, ...]


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise OptimizerInputError(f"{name} must be a finite real number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise OptimizerInputError(f"{name} must be a finite real number")
    return parsed


def _probability(value: object, name: str) -> float:
    parsed = _finite_real(value, name)
    if not 0.0 <= parsed <= 1.0:
        raise OptimizerInputError(f"{name} must be between 0 and 1")
    return parsed


def _validate_nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise OptimizerInputError(f"{name} must be a non-negative integer")
    parsed = int(value)
    if parsed < 0:
        raise OptimizerInputError(f"{name} must be a non-negative integer")
    return parsed


def _validated_estimates(
    estimates: Sequence[TaskEstimate] | Iterable[TaskEstimate],
) -> tuple[TaskEstimate, ...]:
    try:
        items = tuple(estimates)
    except TypeError as exc:
        raise OptimizerInputError("estimates must be an iterable") from exc

    normalized: list[TaskEstimate] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, TaskEstimate):
            raise OptimizerInputError(
                f"estimates[{index}] must be a TaskEstimate"
            )
        if not isinstance(item.task_id, str) or not item.task_id.strip():
            raise OptimizerInputError(
                f"estimates[{index}].task_id must be a non-empty string"
            )
        if item.task_id in seen_ids:
            raise OptimizerInputError(f"duplicate task_id: {item.task_id!r}")
        seen_ids.add(item.task_id)
        if not isinstance(item.category, str) or not item.category.strip():
            raise OptimizerInputError(
                f"estimates[{index}].category must be a non-empty string"
            )

        p_local = _probability(
            item.p_local, f"estimates[{index}].p_local"
        )
        q_remote = _probability(
            item.q_remote, f"estimates[{index}].q_remote"
        )
        cost = _finite_real(
            item.marginal_token_cost,
            f"estimates[{index}].marginal_token_cost",
        )
        if cost < 0.0:
            raise OptimizerInputError(
                f"estimates[{index}].marginal_token_cost must be non-negative"
            )
        normalized.append(
            TaskEstimate(
                task_id=item.task_id,
                category=item.category,
                p_local=p_local,
                q_remote=q_remote,
                marginal_token_cost=cost,
            )
        )
    return tuple(normalized)


def _resolve_pass_k(
    task_count: int,
    *,
    pass_k: int | None,
    pass_rate: float | None,
) -> int:
    if pass_k is not None and pass_rate is not None:
        raise OptimizerInputError("provide pass_k or pass_rate, not both")
    if pass_k is None and pass_rate is None:
        pass_rate = 0.80

    if pass_k is not None:
        resolved = _validate_nonnegative_integer(pass_k, "pass_k")
        if resolved > task_count:
            raise OptimizerInputError("pass_k cannot exceed the task count")
        return resolved

    rate = _probability(pass_rate, "pass_rate")
    return int(math.ceil(rate * task_count))


def poisson_binomial_distribution(
    probabilities: Sequence[float] | Iterable[float],
) -> tuple[float, ...]:
    """Return ``P(X=k)`` for every k under independent Bernoulli trials.

    The dynamic program is exact apart from ordinary floating-point rounding.
    The independence assumption is a modeling assumption, not a claim that
    real task outcomes are uncorrelated.
    """

    try:
        raw = tuple(probabilities)
    except TypeError as exc:
        raise OptimizerInputError("probabilities must be an iterable") from exc
    probs = tuple(_probability(value, f"probabilities[{i}]") for i, value in enumerate(raw))
    return _distribution_validated(probs)


def _distribution_validated(probabilities: Sequence[float]) -> tuple[float, ...]:
    distribution = [1.0]
    for probability in probabilities:
        updated = [0.0] * (len(distribution) + 1)
        for successes, mass in enumerate(distribution):
            updated[successes] += mass * (1.0 - probability)
            updated[successes + 1] += mass * probability
        distribution = updated
    return tuple(distribution)


def poisson_binomial_pass_probability(
    probabilities: Sequence[float] | Iterable[float],
    pass_k: int,
) -> float:
    """Return ``P(number correct >= pass_k)`` under independence."""

    try:
        raw = tuple(probabilities)
    except TypeError as exc:
        raise OptimizerInputError("probabilities must be an iterable") from exc
    probs = tuple(_probability(value, f"probabilities[{i}]") for i, value in enumerate(raw))
    resolved_k = _validate_nonnegative_integer(pass_k, "pass_k")
    if resolved_k > len(probs):
        return 0.0
    if resolved_k == 0:
        return 1.0
    probability = math.fsum(_distribution_validated(probs)[resolved_k:])
    return min(1.0, max(0.0, probability))


def _tail(distribution: Sequence[float]) -> tuple[float, ...]:
    """Return tail[t] = P(X >= t), including t=len(distribution)."""

    max_successes = len(distribution) - 1
    tail = [0.0] * (max_successes + 2)
    running = 0.0
    for successes in range(max_successes, -1, -1):
        running += distribution[successes]
        tail[successes] = min(1.0, max(0.0, running))
    return tuple(tail)


def _half_options(
    estimates: Sequence[TaskEstimate],
) -> tuple[_HalfOption, ...]:
    options: list[_HalfOption] = []
    for mask in range(1 << len(estimates)):
        probabilities: list[float] = []
        cost = 0.0
        count = 0
        for local_index, estimate in enumerate(estimates):
            if mask & (1 << local_index):
                probabilities.append(estimate.q_remote)
                cost += estimate.marginal_token_cost
                count += 1
            else:
                probabilities.append(estimate.p_local)
        pmf = _distribution_validated(probabilities)
        options.append(
            _HalfOption(
                mask=mask,
                cost=cost,
                selected_count=count,
                pmf=pmf,
                tail=_tail(pmf),
            )
        )
    return tuple(options)


def _combined_pass_probability(
    left: _HalfOption,
    right: _HalfOption,
    pass_k: int,
) -> float:
    right_max = len(right.pmf) - 1
    terms: list[float] = []
    for left_successes, left_mass in enumerate(left.pmf):
        required_right = pass_k - left_successes
        if required_right <= 0:
            right_probability = 1.0
        elif required_right > right_max:
            right_probability = 0.0
        else:
            right_probability = right.tail[required_right]
        terms.append(left_mass * right_probability)
    return min(1.0, max(0.0, math.fsum(terms)))


def _indices_from_masks(
    left_mask: int,
    left_count: int,
    right_mask: int,
    right_count: int,
) -> tuple[int, ...]:
    selected = [index for index in range(left_count) if left_mask & (1 << index)]
    selected.extend(
        left_count + index
        for index in range(right_count)
        if right_mask & (1 << index)
    )
    return tuple(selected)


def _lexical_ids(
    indices: Sequence[int], estimates: Sequence[TaskEstimate]
) -> tuple[str, ...]:
    return tuple(sorted(estimates[index].task_id for index in indices))


def _better_feasible(
    candidate: _Candidate,
    incumbent: _Candidate | None,
    estimates: Sequence[TaskEstimate],
) -> bool:
    if incumbent is None:
        return True
    if candidate.cost != incumbent.cost:
        return candidate.cost < incumbent.cost
    if len(candidate.selected_indices) != len(incumbent.selected_indices):
        return len(candidate.selected_indices) < len(incumbent.selected_indices)
    if candidate.probability != incumbent.probability:
        return candidate.probability > incumbent.probability
    return _lexical_ids(candidate.selected_indices, estimates) < _lexical_ids(
        incumbent.selected_indices, estimates
    )


def _better_effort(
    candidate: _Candidate,
    incumbent: _Candidate | None,
    estimates: Sequence[TaskEstimate],
) -> bool:
    if incumbent is None:
        return True
    if candidate.probability != incumbent.probability:
        return candidate.probability > incumbent.probability
    if candidate.cost != incumbent.cost:
        return candidate.cost < incumbent.cost
    if len(candidate.selected_indices) != len(incumbent.selected_indices):
        return len(candidate.selected_indices) < len(incumbent.selected_indices)
    return _lexical_ids(candidate.selected_indices, estimates) < _lexical_ids(
        incumbent.selected_indices, estimates
    )


def _selection(
    estimates: Sequence[TaskEstimate], indices: Sequence[int]
) -> tuple[RemoteSelection, ...]:
    return tuple(
        RemoteSelection(
            input_index=index,
            task_id=estimates[index].task_id,
            category=estimates[index].category,
            p_local=estimates[index].p_local,
            q_remote=estimates[index].q_remote,
            marginal_token_cost=estimates[index].marginal_token_cost,
        )
        for index in sorted(indices)
    )


def _result(
    *,
    estimates: Sequence[TaskEstimate],
    selected_indices: Sequence[int],
    pass_k: int,
    target: float,
    baseline: float,
    predicted: float,
    algorithm: str,
    exact: bool,
    states: int,
    state_cap: int,
) -> OptimizationResult:
    selected = _selection(estimates, selected_indices)
    cost = math.fsum(item.marginal_token_cost for item in selected)
    return OptimizationResult(
        selected=selected,
        pass_k=pass_k,
        task_count=len(estimates),
        target_pass_probability=target,
        baseline_pass_probability=baseline,
        predicted_pass_probability=predicted,
        total_marginal_token_cost=cost,
        target_met=predicted >= target,
        algorithm=algorithm,
        exact=exact,
        states_evaluated=states,
        state_cap=state_cap,
    )


def _select_exact(
    estimates: Sequence[TaskEstimate],
    *,
    pass_k: int,
    target: float,
    baseline: float,
    state_cap: int,
) -> OptimizationResult:
    split = len(estimates) // 2
    left_estimates = estimates[:split]
    right_estimates = estimates[split:]
    left_options = _half_options(left_estimates)
    right_options = _half_options(right_estimates)

    best_feasible: _Candidate | None = None
    best_effort: _Candidate | None = None
    states = 0
    for left in left_options:
        for right in right_options:
            states += 1
            probability = _combined_pass_probability(left, right, pass_k)
            indices = _indices_from_masks(
                left.mask,
                len(left_estimates),
                right.mask,
                len(right_estimates),
            )
            candidate = _Candidate(
                probability=probability,
                cost=left.cost + right.cost,
                selected_indices=indices,
            )
            if _better_effort(candidate, best_effort, estimates):
                best_effort = candidate
            if probability >= target and _better_feasible(
                candidate, best_feasible, estimates
            ):
                best_feasible = candidate

    chosen = best_feasible if best_feasible is not None else best_effort
    assert chosen is not None  # There is always at least the empty subset.
    return _result(
        estimates=estimates,
        selected_indices=chosen.selected_indices,
        pass_k=pass_k,
        target=target,
        baseline=baseline,
        predicted=chosen.probability,
        algorithm="exact_mitm",
        exact=True,
        states=states,
        state_cap=state_cap,
    )


def _greedy_order(estimates: Sequence[TaskEstimate]) -> tuple[int, ...]:
    useful: list[int] = [
        index
        for index, estimate in enumerate(estimates)
        if estimate.q_remote > estimate.p_local
    ]

    def key(index: int) -> tuple[float, float, float, str, int]:
        estimate = estimates[index]
        gain = estimate.q_remote - estimate.p_local
        if estimate.marginal_token_cost == 0.0:
            efficiency = math.inf
        else:
            efficiency = gain / estimate.marginal_token_cost
        return (
            -efficiency,
            -gain,
            estimate.marginal_token_cost,
            estimate.task_id,
            index,
        )

    return tuple(sorted(useful, key=key))


def _select_greedy(
    estimates: Sequence[TaskEstimate],
    *,
    pass_k: int,
    target: float,
    baseline: float,
    state_cap: int,
    algorithm: str,
) -> OptimizationResult:
    selected: list[int] = []
    probabilities = [estimate.p_local for estimate in estimates]
    predicted = baseline
    states = 0
    for index in _greedy_order(estimates):
        if predicted >= target or states >= state_cap:
            break
        probabilities[index] = estimates[index].q_remote
        selected.append(index)
        predicted = poisson_binomial_pass_probability(probabilities, pass_k)
        states += 1

    return _result(
        estimates=estimates,
        selected_indices=selected,
        pass_k=pass_k,
        target=target,
        baseline=baseline,
        predicted=predicted,
        algorithm=algorithm,
        exact=False,
        states=states,
        state_cap=state_cap,
    )


def select_remote_subset(
    estimates: Sequence[TaskEstimate] | Iterable[TaskEstimate],
    *,
    pass_k: int | None = None,
    pass_rate: float | None = None,
    target_pass_probability: float = 0.90,
    exact_limit: int = MAX_EXACT_TASKS,
    max_states: int = DEFAULT_MAX_STATES,
) -> OptimizationResult:
    """Select remote tasks using calibrated marginal probabilities and costs.

    ``pass_k`` and ``pass_rate`` are mutually exclusive.  If neither is given,
    an 80% gate is used and rounded upward with ``ceil``.  The exact method is
    used only when ``n <= exact_limit <= 19`` and all ``2**n`` candidate subsets
    fit under ``max_states``.  Otherwise a deterministic, non-optimal greedy
    fallback is reported explicitly in the result.

    The returned probability is a Poisson-binomial estimate under independence.
    This function neither detects nor compensates for correlated failures.
    """

    items = _validated_estimates(estimates)
    resolved_k = _resolve_pass_k(
        len(items), pass_k=pass_k, pass_rate=pass_rate
    )
    target = _probability(target_pass_probability, "target_pass_probability")
    resolved_limit = _validate_nonnegative_integer(exact_limit, "exact_limit")
    if resolved_limit > MAX_EXACT_TASKS:
        raise OptimizerInputError(
            f"exact_limit cannot exceed {MAX_EXACT_TASKS}"
        )
    resolved_cap = _validate_nonnegative_integer(max_states, "max_states")
    if resolved_cap == 0:
        raise OptimizerInputError("max_states must be greater than zero")

    local_probabilities = tuple(item.p_local for item in items)
    baseline = poisson_binomial_pass_probability(local_probabilities, resolved_k)
    if baseline >= target:
        return _result(
            estimates=items,
            selected_indices=(),
            pass_k=resolved_k,
            target=target,
            baseline=baseline,
            predicted=baseline,
            algorithm="baseline_sufficient",
            exact=True,
            states=0,
            state_cap=resolved_cap,
        )

    if len(items) <= resolved_limit:
        required_states = 1 << len(items)
        if required_states <= resolved_cap:
            return _select_exact(
                items,
                pass_k=resolved_k,
                target=target,
                baseline=baseline,
                state_cap=resolved_cap,
            )
        fallback_algorithm = "greedy_state_cap"
    else:
        fallback_algorithm = "greedy_problem_size"

    return _select_greedy(
        items,
        pass_k=resolved_k,
        target=target,
        baseline=baseline,
        state_cap=resolved_cap,
        algorithm=fallback_algorithm,
    )

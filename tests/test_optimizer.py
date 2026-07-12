from __future__ import annotations

import itertools
import math
import random

import pytest

from app.optimizer import (
    INDEPENDENCE_NOTE,
    OptimizationResult,
    OptimizerInputError,
    TaskEstimate,
    poisson_binomial_distribution,
    poisson_binomial_pass_probability,
    select_remote_subset,
)


def estimate(
    task_id: str,
    p_local: float,
    q_remote: float,
    cost: float,
    category: str = "math",
) -> TaskEstimate:
    return TaskEstimate(task_id, category, p_local, q_remote, cost)


def brute_force(
    estimates: list[TaskEstimate], pass_k: int, target: float
) -> tuple[tuple[int, ...], float, float, bool]:
    candidates: list[tuple[tuple[int, ...], float, float]] = []
    for bits in itertools.product((False, True), repeat=len(estimates)):
        indices = tuple(index for index, selected in enumerate(bits) if selected)
        probabilities = [
            item.q_remote if bits[index] else item.p_local
            for index, item in enumerate(estimates)
        ]
        probability = poisson_binomial_pass_probability(probabilities, pass_k)
        cost = math.fsum(estimates[index].marginal_token_cost for index in indices)
        candidates.append((indices, probability, cost))

    feasible = [candidate for candidate in candidates if candidate[1] >= target]

    def lexical_ids(indices: tuple[int, ...]) -> tuple[str, ...]:
        return tuple(sorted(estimates[index].task_id for index in indices))

    if feasible:
        chosen = min(
            feasible,
            key=lambda item: (
                item[2],
                len(item[0]),
                -item[1],
                lexical_ids(item[0]),
            ),
        )
        met = True
    else:
        chosen = min(
            candidates,
            key=lambda item: (
                -item[1],
                item[2],
                len(item[0]),
                lexical_ids(item[0]),
            ),
        )
        met = False
    return chosen[0], chosen[1], chosen[2], met


def assert_matches_brute_force(
    result: OptimizationResult,
    estimates: list[TaskEstimate],
    pass_k: int,
    target: float,
) -> None:
    indices, probability, cost, target_met = brute_force(
        estimates, pass_k, target
    )
    assert result.selected_indices == indices
    assert result.predicted_pass_probability == pytest.approx(probability, abs=1e-12)
    assert result.total_marginal_token_cost == pytest.approx(cost, abs=1e-12)
    assert result.target_met is target_met
    assert result.exact is True


def test_poisson_binomial_distribution_and_pass_edges():
    assert poisson_binomial_distribution([]) == (1.0,)
    assert poisson_binomial_distribution([0.2, 0.5]) == pytest.approx(
        (0.4, 0.5, 0.1)
    )
    assert poisson_binomial_pass_probability([0.2, 0.5], 0) == 1.0
    assert poisson_binomial_pass_probability([0.2, 0.5], 1) == pytest.approx(0.6)
    assert poisson_binomial_pass_probability([0.2, 0.5], 2) == pytest.approx(0.1)
    assert poisson_binomial_pass_probability([0.2, 0.5], 3) == 0.0


def test_exact_selector_can_prefer_two_cheap_tasks_to_one_expensive_task():
    estimates = [
        estimate("expensive", 0.0, 0.95, 10),
        estimate("cheap-a", 0.0, 0.80, 3),
        estimate("cheap-b", 0.0, 0.80, 3),
    ]
    result = select_remote_subset(
        estimates, pass_k=1, target_pass_probability=0.90
    )

    assert result.algorithm == "exact_mitm"
    assert result.selected_task_ids == ("cheap-a", "cheap-b")
    assert result.total_marginal_token_cost == 6
    assert result.predicted_pass_probability == pytest.approx(0.96)
    assert result.target_met is True
    assert result.states_evaluated == 8


def test_baseline_sufficient_never_adds_zero_cost_remote_work():
    estimates = [
        estimate("a", 0.95, 0.99, 0),
        estimate("b", 0.95, 0.99, 0),
    ]
    result = select_remote_subset(
        estimates, pass_k=1, target_pass_probability=0.90
    )
    assert result.algorithm == "baseline_sufficient"
    assert result.selected == ()
    assert result.states_evaluated == 0
    assert result.exact is True


def test_exact_tie_breaks_by_count_then_probability_then_lexical_id():
    lexical = select_remote_subset(
        [
            estimate("b", 0.0, 0.8, 1),
            estimate("a", 0.0, 0.8, 1),
        ],
        pass_k=1,
        target_pass_probability=0.8,
    )
    assert lexical.selected_task_ids == ("a",)

    probability = select_remote_subset(
        [
            estimate("a", 0.0, 0.8, 1),
            estimate("b", 0.0, 0.9, 1),
        ],
        pass_k=1,
        target_pass_probability=0.7,
    )
    assert probability.selected_task_ids == ("b",)


def test_impossible_target_returns_best_effort_without_harmful_escalations():
    estimates = [
        estimate("already-good", 0.9, 0.1, 1),
        estimate("helpful", 0.0, 0.5, 1),
    ]
    result = select_remote_subset(
        estimates, pass_k=1, target_pass_probability=0.99
    )
    assert result.target_met is False
    assert result.selected_task_ids == ("helpful",)
    assert result.predicted_pass_probability == pytest.approx(0.95)


def test_dynamic_pass_rate_rounds_up_for_current_19_task_shape():
    estimates = [estimate(f"t{i:02}", 1.0, 1.0, 1) for i in range(19)]
    result = select_remote_subset(
        estimates, pass_rate=0.80, target_pass_probability=0.90
    )
    assert result.pass_k == 16
    assert result.task_count == 19
    assert result.selected == ()


def test_default_gate_is_80_percent_and_empty_batch_is_well_defined():
    empty = select_remote_subset([], target_pass_probability=0.9)
    assert empty.pass_k == 0
    assert empty.predicted_pass_probability == 1.0
    assert empty.target_met is True

    five = select_remote_subset(
        [estimate(str(index), 1.0, 1.0, 0) for index in range(5)],
        target_pass_probability=0.9,
    )
    assert five.pass_k == 4


def test_result_surfaces_independence_limit_and_structured_selection():
    result = select_remote_subset(
        [estimate("task", 0.0, 1.0, 7, "logic")],
        pass_k=1,
        target_pass_probability=0.9,
    )
    assert result.correlation_modeled is False
    assert result.assumption_note == INDEPENDENCE_NOTE
    assert "correlation is not modeled" in result.assumption_note
    assert result.selected[0].category == "logic"
    assert result.selected[0].input_index == 0
    assert result.selected[0].p_local == 0.0
    assert result.selected[0].q_remote == 1.0


def test_exact_matches_independent_brute_force_on_many_small_random_cases():
    rng = random.Random(20260713)
    for _case in range(100):
        n = rng.randint(1, 8)
        estimates = []
        for index in range(n):
            p_local = rng.random() * 0.8
            # Include both beneficial and harmful remote options.
            q_remote = rng.random()
            estimates.append(
                estimate(
                    f"task-{index}",
                    p_local,
                    q_remote,
                    rng.randint(0, 9),
                    rng.choice(("math", "logic", "code")),
                )
            )
        pass_k = rng.randint(0, n)
        target = rng.random()
        result = select_remote_subset(
            estimates,
            pass_k=pass_k,
            target_pass_probability=target,
            max_states=1 << n,
        )
        assert_matches_brute_force(result, estimates, pass_k, target)


def test_state_cap_forces_bounded_conservative_greedy_fallback():
    estimates = [estimate(f"t{i}", 0.0, 0.9, i + 1) for i in range(5)]
    result = select_remote_subset(
        estimates,
        pass_k=1,
        target_pass_probability=0.999,
        max_states=2,
    )
    assert result.algorithm == "greedy_state_cap"
    assert result.exact is False
    assert result.states_evaluated == 2
    assert result.states_evaluated <= result.state_cap
    assert result.selected_task_ids == ("t0", "t1")


def test_problem_larger_than_exact_limit_uses_greedy_and_stops_at_target():
    estimates = [estimate(f"t{i:02}", 0.0, 0.1, 1) for i in range(20)]
    result = select_remote_subset(
        estimates, pass_k=1, target_pass_probability=0.5
    )
    assert result.algorithm == "greedy_problem_size"
    assert result.exact is False
    assert result.target_met is True
    assert 0 < result.states_evaluated < len(estimates)


def test_greedy_never_selects_remote_probability_that_is_not_an_improvement():
    estimates = [
        estimate("harmful", 0.8, 0.1, 0),
        estimate("neutral", 0.5, 0.5, 0),
        estimate("helpful", 0.0, 0.6, 2),
    ]
    result = select_remote_subset(
        estimates,
        pass_k=2,
        target_pass_probability=0.99,
        exact_limit=0,
    )
    assert result.algorithm == "greedy_problem_size"
    assert result.selected_task_ids == ("helpful",)


@pytest.mark.parametrize(
    "probabilities",
    [
        [-0.01],
        [1.01],
        [math.nan],
        [math.inf],
        [True],
        ["0.5"],
    ],
)
def test_poisson_binomial_rejects_invalid_probabilities(probabilities):
    with pytest.raises(OptimizerInputError):
        poisson_binomial_distribution(probabilities)


@pytest.mark.parametrize("pass_k", [-1, 1.5, True, "1"])
def test_poisson_binomial_rejects_invalid_pass_k(pass_k):
    with pytest.raises(OptimizerInputError):
        poisson_binomial_pass_probability([0.5], pass_k)


@pytest.mark.parametrize(
    "bad_estimate",
    [
        TaskEstimate("", "math", 0.5, 0.6, 1),
        TaskEstimate("t", "", 0.5, 0.6, 1),
        TaskEstimate("t", "math", -0.1, 0.6, 1),
        TaskEstimate("t", "math", 0.5, 1.1, 1),
        TaskEstimate("t", "math", math.nan, 0.6, 1),
        TaskEstimate("t", "math", 0.5, 0.6, -1),
        TaskEstimate("t", "math", 0.5, 0.6, math.inf),
        TaskEstimate("t", "math", True, 0.6, 1),
    ],
)
def test_selector_rejects_invalid_task_estimates(bad_estimate):
    with pytest.raises(OptimizerInputError):
        select_remote_subset([bad_estimate], pass_k=1)


def test_selector_rejects_duplicate_ids_and_non_estimate_items():
    duplicate = estimate("same", 0.5, 0.6, 1)
    with pytest.raises(OptimizerInputError, match="duplicate task_id"):
        select_remote_subset([duplicate, duplicate], pass_k=1)
    with pytest.raises(OptimizerInputError, match="TaskEstimate"):
        select_remote_subset([object()], pass_k=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pass_k": 1, "pass_rate": 0.8},
        {"pass_k": -1},
        {"pass_k": 2},
        {"pass_k": True},
        {"pass_rate": -0.1},
        {"pass_rate": 1.1},
        {"pass_rate": math.nan},
        {"target_pass_probability": -0.1},
        {"target_pass_probability": 1.1},
        {"target_pass_probability": math.inf},
        {"exact_limit": -1},
        {"exact_limit": 20},
        {"exact_limit": True},
        {"max_states": 0},
        {"max_states": -1},
        {"max_states": True},
    ],
)
def test_selector_rejects_invalid_settings(kwargs):
    with pytest.raises(OptimizerInputError):
        select_remote_subset([estimate("t", 0.5, 0.6, 1)], **kwargs)


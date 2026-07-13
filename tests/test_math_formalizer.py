from fractions import Fraction
import json

import pytest

from app.math_formalizer import (
    MathFormalizationError,
    evaluate_math_formalization,
    repair_single_result_math_answer,
    render_math_formalization,
)


def test_discount_tank_and_area_are_evaluated_exactly() -> None:
    payload = json.dumps(
        {
            "Final price ($)": "120 * (1 - 25 / 100)",
            "Water remaining (L)": "50 - 3 * 8",
            "Area (cm^2)": "3.1416 * 5 ** 2",
        }
    )

    results = evaluate_math_formalization(payload)

    assert [result.value for result in results] == [
        Fraction(90),
        Fraction(26),
        Fraction(7854, 100),
    ]
    assert [result.value_text for result in results] == ["90", "26", "78.54"]
    assert render_math_formalization(payload).splitlines() == [
        "Final price ($): 90 (120 * (1 - 25 / 100) = 90).",
        "Water remaining (L): 26 (50 - 3 * 8 = 26).",
        "Area (cm^2): 78.54 (3.1416 * 5 ** 2 = 78.54).",
    ]


def test_multi_result_recipe_preserves_order_and_units() -> None:
    payload = json.dumps(
        {
            "Sugar needed (cups)": "0.75 * 30 / 12",
            "Total sugar cost ($)": "0.75 * 30 / 12 * 2.40",
        }
    )

    results = evaluate_math_formalization(payload)

    assert [(result.label, result.value_text) for result in results] == [
        ("Sugar needed (cups)", "1.875"),
        ("Total sugar cost ($)", "4.5"),
    ]


def test_precedence_parentheses_unary_and_decimals_are_exact() -> None:
    payload = '{"Combined score": "-(2 + 3) * -0.5 + 2 ** 3", "Inverse": "2 ** -3"}'

    results = evaluate_math_formalization(payload)

    assert results[0].value == Fraction(21, 2)
    assert results[0].value_text == "10.5"
    assert results[1].value == Fraction(1, 8)
    assert results[1].value_text == "0.125"


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "open('/etc/passwd')",
        "value + 1",
        "(1).__class__",
        "[1, 2][0]",
        "1 // 2",
        "1 % 2",
        "True + 1",
    ],
)
def test_python_constructs_and_unsupported_operators_are_rejected(expression: str) -> None:
    with pytest.raises(MathFormalizationError):
        evaluate_math_formalization(json.dumps({"Result": expression}))


@pytest.mark.parametrize(
    "expression",
    [
        "1000000000000001",
        "10 ** 13",
        "1000000000 ** 3",
        "1 / 0",
        "0 ** -1",
        "4 ** 0.5",
        "0.0000000000001",
    ],
)
def test_overflow_bad_exponents_zero_and_denominator_bounds_are_rejected(
    expression: str,
) -> None:
    with pytest.raises(MathFormalizationError):
        evaluate_math_formalization(json.dumps({"Result": expression}))


def test_compact_rational_is_allowed_but_unwieldy_nonterminating_result_is_rejected() -> None:
    compact = evaluate_math_formalization('{"Share": "1 / 3"}')
    assert compact[0].value_text == "1/3"

    with pytest.raises(MathFormalizationError, match="non-terminating"):
        evaluate_math_formalization('{"Share": "1 / 10007"}')


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "{}",
        '{"Result": true}',
        '{"Result": ["1 + 2"]}',
        '{"Result": {"expression": "1 + 2"}}',
        '{"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"}',
        '{"": "1 + 2"}',
        '{"Bad: label": "1 + 2"}',
        '{"Result": ""}',
        "not json",
    ],
)
def test_bad_payload_shapes_fail_closed(payload: str) -> None:
    with pytest.raises(MathFormalizationError):
        evaluate_math_formalization(payload)


def test_exact_and_cosmetic_duplicate_labels_are_rejected() -> None:
    with pytest.raises(MathFormalizationError, match="duplicate JSON label"):
        evaluate_math_formalization('{"Result": "1", "Result": "2"}')

    with pytest.raises(MathFormalizationError, match="indistinguishable"):
        evaluate_math_formalization(
            '{"Total cost ($)": "1", "total-cost $": "2"}'
        )


def test_atomic_rejection_does_not_return_safe_prefix() -> None:
    payload = '{"Safe result": "2 + 2", "Unsafe result": "1 / 0"}'

    with pytest.raises(MathFormalizationError):
        evaluate_math_formalization(payload)


def test_repairs_compound_population_projection_and_discards_wrong_rhs() -> None:
    prompt = (
        "A town has 20,000 residents and grows by 4% one year and 3% the next. "
        "What is the final population?"
    )
    answer = (
        r"$20000 \times (1 + 0.04) \times (1 + 0.03) = 21200$"
        "\nFinal population: 21200 residents"
    )

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: 21424 residents. "
        "Calculation: 20000 × (1 + 0.04) × (1 + 0.03) = 21424."
    )


def test_repairs_latex_area_with_power_and_unit_after_math_span() -> None:
    prompt = (
        "A square plot has side 20 metres and 35% is unavailable. "
        "What is half the usable area in square metres?"
    )
    answer = r"$20 ^ 2 \times (1 - 0.35) / 2 = 351.0$ square metres"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: 130 square metres. "
        "Calculation: 20 ^ 2 × (1 - 0.35) / 2 = 130."
    )


def test_repairs_tank_division_and_preserves_immediate_unit() -> None:
    prompt = (
        "A tank's 180 litres are split equally among three tanks, then 15 litres "
        "are drained. How many litres remain in one tank?"
    )
    answer = r"$180 \div 3 - 15 = 30$ litres"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: 45 litres. Calculation: 180 / 3 - 15 = 45."
    )


def test_probability_keeps_exact_rational_instead_of_rounded_decimal() -> None:
    prompt = (
        "A bag has three red balls out of five, then two winning slots out of four. "
        "What is the probability of both events?"
    )
    answer = "3 / 5 * 2 / 4 = 0.4"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: 3/10. Calculation: 3 / 5 × 2 / 4 = 3/10."
    )


def test_repairs_currency_with_thousands_separator() -> None:
    prompt = "An item costs $1,200 and receives a 15% discount. What is its final price?"
    answer = r"Calculation: $1,200 \times (1 - 0.15) = $1,000"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: $1020.00. Calculation: 1200 × (1 - 0.15) = 1020.00."
    )


def test_currency_uses_decimal_round_half_up_to_exactly_two_places() -> None:
    prompt = "A service costs $84 before adjustments. What is the final price?"
    answer = r"$84 \times 0.85 \times 1.07 = 76.39$"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: $76.40. Calculation: 84 × 0.85 × 1.07 = 76.40."
    )

    tie_prompt = "A calculated charge is based on $1.005. What is the final charge?"
    tie_answer = "$1.005 * 1 = $1.00"
    assert repair_single_result_math_answer(tie_prompt, tie_answer) == (
        "Final verified value: $1.01. Calculation: 1.005 × 1 = 1.01."
    )


def test_currency_prompt_beats_incidental_year_unit_for_compound_balance() -> None:
    prompt = (
        "A $1,000 balance grows by 5% per year for 2 years. "
        "What is the final balance?"
    )
    answer = (
        r"$1000 \times (1 + 0.05) ^ 2 = 1102.50$"
        "\nFinal balance: $1102.50"
    )

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: $1102.50. "
        "Calculation: 1000 × (1 + 0.05) ^ 2 = 1102.50."
    )


def test_percentage_unit_from_single_question_takes_priority_over_input_units() -> None:
    prompt = "A crate has 80 items and 20 remain. What percentage of the items remain?"
    answer = "20 / 80 * 100 = 20"

    assert repair_single_result_math_answer(prompt, answer) == (
        "Final verified value: 25%. Calculation: 20 / 80 × 100 = 25."
    )


@pytest.mark.parametrize(
    ("prompt", "answer"),
    [
        ("Solve 2x + 3 = 11. What is x?", "2x + 3 = 11"),
        (
            "A rectangle is 5 by 4. Calculate its area and perimeter?",
            "5 * 4 = 20 square metres",
        ),
        (
            "A recipe scales from 4 to 10 servings. How much flour and what total cost?",
            "2 * 10 / 4 = 5 cups",
        ),
        ("What is the result?", r"__import__('os') + 1 = 2"),
        ("What is 200 less 15 percent?", "200 * 15% = 30"),
        ("What is the result?", "2 + 2 = 4 and 3 + 3 = 6"),
        ("What is 20 plus 5?", "The answer is 25."),
        ("What is 20 plus 5? Really?", "20 + 5 = 24"),
    ],
)
def test_repair_abstains_on_linear_multi_result_unsafe_and_ambiguous_answers(
    prompt: str,
    answer: str,
) -> None:
    assert repair_single_result_math_answer(prompt, answer) == answer

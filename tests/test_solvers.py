from __future__ import annotations

from decimal import Decimal
import unittest

from app.solvers import (
    ArithmeticProgramError,
    CSPProgramError,
    CSPStateLimitExceeded,
    CSPStatus,
    SolverLimitExceeded,
    solve_arithmetic,
    solve_csp,
)


def ref(name: str) -> dict[str, str]:
    return {"ref": name}


def var(name: str) -> dict[str, str]:
    return {"var": name}


def literal(value: str | int) -> dict[str, str | int]:
    return {"value": value}


class ArithmeticSolverTests(unittest.TestCase):
    def test_multi_step_decimal_program_preserves_units_and_trace(self) -> None:
        program = {
            "inputs": {"stock": {"value": "2400", "unit": "units"}},
            "steps": [
                {
                    "name": "q1_sold",
                    "op": "percent_of",
                    "args": [ref("stock"), "37"],
                },
                {
                    "name": "after_q1",
                    "op": "subtract",
                    "args": [ref("stock"), ref("q1_sold")],
                },
                {
                    "name": "after_restock",
                    "op": "add",
                    "args": [ref("after_q1"), {"ref": "restock"}],
                },
                {
                    "name": "remaining",
                    "op": "subtract",
                    "args": [ref("after_restock"), ref("q3_sold")],
                },
            ],
            "result": "remaining",
        }
        program["inputs"].update(  # type: ignore[union-attr]
            {
                "restock": {"value": 800, "unit": "units"},
                "q3_sold": {"value": "640", "unit": "units"},
            }
        )

        solution = solve_arithmetic(program)

        self.assertEqual(solution.value, Decimal("1672"))
        self.assertEqual(solution.unit, "units")
        self.assertEqual(
            [entry.name for entry in solution.trace],
            ["q1_sold", "after_q1", "after_restock", "remaining"],
        )
        self.assertEqual(solution.trace[0].output, solution.values["q1_sold"])
        self.assertEqual(solution.values["q1_sold"].value, Decimal("888"))
        with self.assertRaises(TypeError):
            solution.values["tamper"] = solution.values["stock"]  # type: ignore[index]

    def test_supported_operations_are_decimal_and_deterministic(self) -> None:
        solution = solve_arithmetic(
            {
                "inputs": {
                    "total": {"value": "10.00", "unit": "kg"},
                    "groups": "4",
                },
                "steps": [
                    {
                        "name": "after_discount",
                        "op": "remaining_after_percent",
                        "args": [ref("total"), "12.5"],
                    },
                    {
                        "name": "twice",
                        "op": "multiply",
                        "args": [ref("after_discount"), "2"],
                    },
                    {
                        "name": "per_group",
                        "op": "divide",
                        "args": [ref("twice"), ref("groups")],
                    },
                    {
                        "name": "rounded",
                        "op": "quantize",
                        "args": [ref("per_group"), "0.01"],
                    },
                    {
                        "name": "containers",
                        "op": "ceil_divide",
                        "args": [ref("rounded"), "2"],
                    },
                ],
                "result": "containers",
            }
        )

        self.assertEqual(solution.values["after_discount"].value, Decimal("8.7500"))
        self.assertEqual(solution.values["twice"].value, Decimal("17.5000"))
        self.assertEqual(solution.values["per_group"].value, Decimal("4.3750"))
        self.assertEqual(solution.values["rounded"].value, Decimal("4.38"))
        self.assertEqual(solution.value, Decimal("3"))
        self.assertEqual(solution.unit, "kg")

    def test_dividing_like_units_yields_dimensionless_result(self) -> None:
        solution = solve_arithmetic(
            {
                "inputs": {
                    "distance": {"value": "100", "unit": "m"},
                    "segment": {"value": "25", "unit": "m"},
                },
                "steps": [
                    {
                        "name": "count",
                        "op": "ceil_divide",
                        "args": [ref("distance"), ref("segment")],
                    }
                ],
                "result": "count",
            }
        )
        self.assertEqual(solution.value, Decimal(4))
        self.assertIsNone(solution.unit)

    def test_reference_validation_rejects_forward_refs_and_shadowing(self) -> None:
        with self.assertRaisesRegex(ArithmeticProgramError, "unknown or future"):
            solve_arithmetic(
                {
                    "inputs": {},
                    "steps": [
                        {"name": "a", "op": "add", "args": [ref("b"), "1"]},
                        {"name": "b", "op": "add", "args": ["1", "1"]},
                    ],
                    "result": "a",
                }
            )
        with self.assertRaisesRegex(ArithmeticProgramError, "duplicate arithmetic name"):
            solve_arithmetic(
                {
                    "inputs": {"a": "1"},
                    "steps": [{"name": "a", "op": "add", "args": ["1", "1"]}],
                    "result": "a",
                }
            )

    def test_step_and_value_caps_fail_before_execution(self) -> None:
        program = {
            "inputs": {"x": "1"},
            "steps": [{"name": "y", "op": "divide", "args": ["1", "0"]}],
            "result": "y",
        }
        with self.assertRaises(SolverLimitExceeded):
            solve_arithmetic(program, max_steps=0)
        with self.assertRaises(SolverLimitExceeded):
            solve_arithmetic(program, max_values=1)

    def test_unsafe_or_ambiguous_arithmetic_is_rejected(self) -> None:
        bad_programs = [
            {
                "inputs": {"x": "1"},
                "steps": [
                    {
                        "name": "pwn",
                        "op": "__import__",
                        "args": ["os", "system"],
                    }
                ],
                "result": "pwn",
            },
            {"inputs": {"x": "NaN"}, "steps": [], "result": "x"},
            {"inputs": {"x": float("inf")}, "steps": [], "result": "x"},
            {
                "inputs": {"x": "__import__('os').system('false')"},
                "steps": [],
                "result": "x",
            },
            {
                "inputs": {"m": {"value": "2", "unit": "m"}},
                "steps": [
                    {"name": "bad", "op": "add", "args": [ref("m"), "3"]}
                ],
                "result": "bad",
            },
            {
                "inputs": {"x": "1"},
                "steps": [
                    {"name": "bad", "op": "divide", "args": [ref("x"), "0"]}
                ],
                "result": "bad",
            },
        ]
        for program in bad_programs:
            with self.subTest(program=program):
                with self.assertRaises(ArithmeticProgramError):
                    solve_arithmetic(program)

    def test_mapping_schema_is_strict(self) -> None:
        with self.assertRaisesRegex(ArithmeticProgramError, "unsupported fields"):
            solve_arithmetic(
                {
                    "inputs": {"x": "1"},
                    "steps": [],
                    "result": "x",
                    "python": "open('/tmp/pwned','w')",
                }
            )
        with self.assertRaisesRegex(ArithmeticProgramError, "unsupported fields"):
            solve_arithmetic(
                {
                    "inputs": {"x": "1"},
                    "steps": [
                        {
                            "name": "y",
                            "op": "add",
                            "args": ["1", "2"],
                            "exec": "malicious",
                        }
                    ],
                    "result": "y",
                }
            )


class CSPSolverTests(unittest.TestCase):
    def test_unique_all_different_puzzle(self) -> None:
        solution = solve_csp(
            {
                "domains": {
                    "sam": ["cat", "dog", "bird"],
                    "jo": ["cat", "dog", "bird"],
                    "lee": ["cat", "dog", "bird"],
                },
                "constraints": [
                    {
                        "op": "all_different",
                        "args": [var("sam"), var("jo"), var("lee")],
                    },
                    {"op": "neq", "args": [var("sam"), literal("bird")]},
                    {"op": "eq", "args": [var("jo"), literal("dog")]},
                ],
            }
        )

        self.assertEqual(solution.status, CSPStatus.UNIQUE)
        self.assertTrue(solution.exhaustive)
        self.assertEqual(
            dict(solution.solutions[0]),
            {"sam": "cat", "jo": "dog", "lee": "bird"},
        )
        with self.assertRaises(TypeError):
            solution.solutions[0]["sam"] = "bird"  # type: ignore[index]

    def test_zero_and_multiple_outcomes_are_distinguished(self) -> None:
        zero = solve_csp(
            {
                "domains": {"x": [1, 2]},
                "constraints": [
                    {"op": "eq", "args": [var("x"), literal(1)]},
                    {"op": "eq", "args": [var("x"), literal(2)]},
                ],
            }
        )
        multiple = solve_csp({"domains": {"x": [1, 2, 3]}})

        self.assertEqual(zero.status, CSPStatus.ZERO)
        self.assertEqual(zero.solutions, ())
        self.assertTrue(zero.exhaustive)
        self.assertEqual(multiple.status, CSPStatus.MULTIPLE)
        self.assertEqual(len(multiple.solutions), 2)
        self.assertFalse(multiple.exhaustive)

    def test_before_and_immediately_before_use_explicit_order(self) -> None:
        solution = solve_csp(
            {
                "domains": {
                    "alice": ["Mon", "Tue", "Wed"],
                    "bob": ["Mon", "Tue", "Wed"],
                    "cara": ["Mon", "Tue", "Wed"],
                },
                "order": ["Mon", "Tue", "Wed"],
                "constraints": [
                    {
                        "op": "all_different",
                        "args": [var("alice"), var("bob"), var("cara")],
                    },
                    {
                        "op": "immediately_before",
                        "args": [var("alice"), var("bob")],
                    },
                    {"op": "before", "args": [var("bob"), var("cara")]},
                ],
            }
        )
        self.assertEqual(solution.status, CSPStatus.UNIQUE)
        self.assertEqual(
            dict(solution.solutions[0]),
            {"alice": "Mon", "bob": "Tue", "cara": "Wed"},
        )

    def test_numeric_order_needs_no_explicit_order(self) -> None:
        solution = solve_csp(
            {
                "domains": {
                    "a": [1, 2],
                    "b": [1, 2],
                    "unrelated_pet": ["cat"],
                },
                "constraints": [
                    {"op": "before", "args": [var("a"), var("b")]},
                    {"op": "immediately_before", "args": [var("a"), var("b")]},
                ],
            }
        )
        self.assertEqual(solution.status, CSPStatus.UNIQUE)
        self.assertEqual(
            dict(solution.solutions[0]),
            {"a": 1, "b": 2, "unrelated_pet": "cat"},
        )

    def test_state_cap_never_returns_a_false_unique_result(self) -> None:
        with self.assertRaises(CSPStateLimitExceeded):
            solve_csp({"domains": {"x": [1, 2]}}, max_states=1)

    def test_csp_reference_and_constraint_validation(self) -> None:
        programs = [
            {
                "domains": {"x": [1]},
                "constraints": [{"op": "eq", "args": [var("missing"), literal(1)]}],
            },
            {
                "domains": {"x": [1]},
                "constraints": [
                    {"op": "all_different", "args": [var("x"), literal(1)]}
                ],
            },
            {
                "domains": {"x": [1]},
                "constraints": [{"op": "python", "args": [var("x"), literal(1)]}],
            },
            {
                "domains": {"x": [1]},
                "constraints": [{"op": "eq", "args": ["x", 1]}],
            },
            {
                "domains": {"x": [1, 1]},
            },
            {
                "domains": {"x": [True, False]},
            },
        ]
        for program in programs:
            with self.subTest(program=program):
                with self.assertRaises(CSPProgramError):
                    solve_csp(program)

    def test_string_order_constraints_require_complete_explicit_order(self) -> None:
        with self.assertRaisesRegex(CSPProgramError, "explicit program.order"):
            solve_csp(
                {
                    "domains": {"x": ["Mon"], "y": ["Tue"]},
                    "constraints": [{"op": "before", "args": [var("x"), var("y")]}],
                }
            )
        with self.assertRaisesRegex(CSPProgramError, "omits values"):
            solve_csp(
                {
                    "domains": {"x": ["Mon"], "y": ["Tue"]},
                    "order": ["Mon"],
                    "constraints": [{"op": "before", "args": [var("x"), var("y")]}],
                }
            )

    def test_empty_domain_is_a_valid_unsatisfiable_problem(self) -> None:
        solution = solve_csp({"domains": {"x": []}})
        self.assertEqual(solution.status, CSPStatus.ZERO)
        self.assertEqual(solution.states_explored, 0)
        self.assertTrue(solution.exhaustive)

    def test_declared_csp_caps_are_enforced(self) -> None:
        with self.assertRaises(SolverLimitExceeded):
            solve_csp({"domains": {"x": [1], "y": [1]}}, max_variables=1)
        with self.assertRaises(SolverLimitExceeded):
            solve_csp({"domains": {"x": [1, 2]}}, max_domain_size=1)
        with self.assertRaises(SolverLimitExceeded):
            solve_csp(
                {
                    "domains": {"x": [1]},
                    "constraints": [{"op": "eq", "args": [var("x"), literal(1)]}],
                },
                max_constraints=0,
            )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import ast
import unittest

from app.code_repairs import repair_inclusive_adjacent_interval_merge


PROMPT = (
    "Write a Python function merge_ranges(intervals) for unsorted inclusive "
    "integer intervals [start, end]. Merge intervals that overlap or touch "
    "at adjacent integers, and return sorted [start, end] lists. Return [] "
    "for empty input."
)

OVERLAP_ONLY = """def merge_ranges(intervals):
    if not intervals:
        return []
    intervals.sort()
    result = [intervals[0]]
    for i in range(1, len(intervals)):
        prev = result[-1]
        curr = intervals[i]
        if curr[0] <= prev[1]:
            prev[1] = max(prev[1], curr[1])
        else:
            result.append(curr)
    return result
"""


class AdjacentIntervalRepairTests(unittest.TestCase):
    def test_repairs_observed_overlap_only_near_miss(self) -> None:
        repaired = repair_inclusive_adjacent_interval_merge(
            PROMPT, OVERLAP_ONLY, "merge_ranges"
        )

        self.assertIsNotNone(repaired)
        assert repaired is not None
        self.assertIn("curr[0] <= prev[1] + 1", repaired)
        namespace: dict[str, object] = {}
        exec(compile(repaired, "<test>", "exec"), namespace, namespace)
        function = namespace["merge_ranges"]
        self.assertEqual(function([[8, 8], [5, 6], [7, 7]]), [[5, 8]])
        self.assertEqual(function([[-5, -3], [0, 2]]), [[-5, -3], [0, 2]])

    def test_preserves_python_fence_and_function_signature(self) -> None:
        answer = f"```python\n{OVERLAP_ONLY.rstrip()}\n```"
        repaired = repair_inclusive_adjacent_interval_merge(
            PROMPT, answer, "merge_ranges"
        )

        self.assertIsNotNone(repaired)
        assert repaired is not None
        self.assertTrue(repaired.startswith("```python\n"))
        self.assertTrue(repaired.endswith("\n```"))
        source = repaired.removeprefix("```python\n").removesuffix("\n```")
        function = ast.parse(source).body[0]
        self.assertIsInstance(function, ast.FunctionDef)
        assert isinstance(function, ast.FunctionDef)
        self.assertEqual(function.name, "merge_ranges")
        self.assertEqual([argument.arg for argument in function.args.args], ["intervals"])

    def test_requires_every_explicit_integer_adjacency_signal(self) -> None:
        weakened = (
            PROMPT.replace("inclusive ", ""),
            PROMPT.replace("integer intervals", "intervals").replace(
                "adjacent integers", "adjacent values"
            ),
            PROMPT.replace("overlap or touch at adjacent integers", "overlap"),
            PROMPT.replace("Merge intervals", "Return intervals"),
        )
        for prompt in weakened:
            with self.subTest(prompt=prompt):
                self.assertIsNone(
                    repair_inclusive_adjacent_interval_merge(
                        prompt, OVERLAP_ONLY, "merge_ranges"
                    )
                )

    def test_does_not_rewrite_already_correct_code(self) -> None:
        correct = OVERLAP_ONLY.replace(
            "curr[0] <= prev[1]", "curr[0] <= prev[1] + 1"
        )
        self.assertIsNone(
            repair_inclusive_adjacent_interval_merge(
                PROMPT, correct, "merge_ranges"
            )
        )

    def test_fails_closed_when_baseline_has_other_semantic_errors(self) -> None:
        wrong = OVERLAP_ONLY.replace("intervals.sort()", "intervals.reverse()")
        self.assertIsNone(
            repair_inclusive_adjacent_interval_merge(PROMPT, wrong, "merge_ranges")
        )

    def test_fails_closed_on_ambiguous_double_guard(self) -> None:
        ambiguous = OVERLAP_ONLY.replace(
            "if curr[0] <= prev[1]:\n            prev[1] = max(prev[1], curr[1])",
            "if curr[0] <= prev[1]:\n            if curr[0] <= prev[1]:\n                prev[1] = max(prev[1], curr[1])",
        )
        self.assertIsNone(
            repair_inclusive_adjacent_interval_merge(
                PROMPT, ambiguous, "merge_ranges"
            )
        )

    def test_rejects_unsafe_or_mixed_code_payloads(self) -> None:
        candidates = (
            "import os\n" + OVERLAP_ONLY,
            OVERLAP_ONLY.replace(
                "intervals.sort()", "__import__('os').system('true')"
            ),
            "Here is the answer:\n```python\n" + OVERLAP_ONLY + "```",
        )
        for candidate in candidates:
            with self.subTest(candidate=candidate[:30]):
                self.assertIsNone(
                    repair_inclusive_adjacent_interval_merge(
                        PROMPT, candidate, "merge_ranges"
                    )
                )


if __name__ == "__main__":
    unittest.main()

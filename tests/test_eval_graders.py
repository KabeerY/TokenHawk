from __future__ import annotations

import unittest

from eval.generators import generate_objective_bank
from eval.grading import AssessmentKind, Verdict, grade_answer
from eval.schema import DatasetSplit, TaskCategory


class ObjectiveGraderTests(unittest.TestCase):
    def _task(self, split: DatasetSplit, category: TaskCategory):
        return next(task for task in generate_objective_bank(split, seed=3, per_family=1) if task.category is category)

    def test_code_tests_are_strong_evidence_while_failures_are_definitive(self) -> None:
        task = self._task(DatasetSplit.DEV, TaskCategory.CODE)
        passing = grade_answer(task, task.gold_answer or "")
        self.assertIsNone(passing.verified_correct)
        self.assertTrue(passing.rubric_pass)
        self.assertEqual(passing.checks[-1].kind, AssessmentKind.STRONG_EVIDENCE)
        wrong = "def clamp(value, low, high):\n    return value"
        self.assertFalse(grade_answer(task, wrong).verified_correct)

    def test_debug_pass_is_reviewable_but_debug_failure_is_definitive(self) -> None:
        task = self._task(DatasetSplit.BLIND, TaskCategory.DEBUG)
        passing = grade_answer(task, task.gold_answer or "")
        self.assertEqual(passing.verdict, Verdict.REVIEW_NEEDED)
        self.assertEqual(passing.checks[-1].kind, AssessmentKind.STRONG_EVIDENCE)
        wrong = "def count_items(values, target):\n    return 0"
        failing = grade_answer(task, wrong)
        self.assertEqual(failing.verdict, Verdict.VERIFIED_FAIL)
        self.assertEqual(failing.checks[-1].kind, AssessmentKind.OBJECTIVE)

    def test_semantic_categories_always_require_review(self) -> None:
        for category in (TaskCategory.FACTUAL, TaskCategory.SENTIMENT, TaskCategory.SUMMARY):
            task = self._task(DatasetSplit.CAL, category)
            with self.subTest(category=category.value):
                result = grade_answer(task, task.gold_answer or "")
                self.assertTrue(result.rubric_pass)
                self.assertIsNone(result.verified_correct)
                self.assertEqual(result.verdict, Verdict.REVIEW_NEEDED)

    def test_logic_assignment_requires_every_assignment(self) -> None:
        task = self._task(DatasetSplit.TRAIN, TaskCategory.LOGIC)
        passing = grade_answer(task, task.gold_answer or "")
        self.assertIsNone(passing.verified_correct)
        self.assertTrue(passing.rubric_pass)
        partial = (task.gold_answer or "").split(";")[0]
        self.assertFalse(grade_answer(task, partial).verified_correct)

    def test_format_violation_is_hard_failure(self) -> None:
        task = self._task(DatasetSplit.BLIND, TaskCategory.SUMMARY)
        malformed = "1. Inspect equipment.\n2. Record readings."
        result = grade_answer(task, malformed)
        self.assertFalse(result.verified_correct)
        self.assertFalse(result.rubric_pass)


if __name__ == "__main__":
    unittest.main()

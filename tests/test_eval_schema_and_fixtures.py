from __future__ import annotations

import unittest

from eval.fixtures import load_organizer_retired_tasks
from eval.grading import Verdict, grade_answer
from eval.schema import DatasetSplit, EvalTask


class RetiredFixtureTests(unittest.TestCase):
    def test_retired_fixture_has_every_published_case(self) -> None:
        tasks = load_organizer_retired_tasks()
        self.assertEqual(
            [task.task_id for task in tasks],
            ["T01", "T01b", "T01c", "T02", "T02b", "T03", "T03b", "T04", "T04b", "T05"],
        )
        self.assertTrue(all(task.split is DatasetSplit.RETIRED for task in tasks))

    def test_schema_round_trip(self) -> None:
        task = load_organizer_retired_tasks()[0]
        self.assertEqual(EvalTask.from_dict(task.to_dict()), task)

    def test_all_gold_answers_satisfy_their_rubrics(self) -> None:
        for task in load_organizer_retired_tasks():
            with self.subTest(task=task.task_id):
                result = grade_answer(task, task.gold_answer or "")
                self.assertTrue(result.rubric_pass, result.checks)

    def test_semantic_coverage_never_claims_verified_accuracy(self) -> None:
        factual = load_organizer_retired_tasks()[0]
        result = grade_answer(factual, factual.gold_answer or "")
        self.assertIsNone(result.verified_correct)
        self.assertEqual(result.verdict, Verdict.REVIEW_NEEDED)

    def test_objective_math_failure_is_verified(self) -> None:
        math_task = next(task for task in load_organizer_retired_tasks() if task.task_id == "T02")
        result = grade_answer(math_task, "1,671 units remain.")
        self.assertFalse(result.verified_correct)
        self.assertEqual(result.verdict, Verdict.VERIFIED_FAIL)


if __name__ == "__main__":
    unittest.main()

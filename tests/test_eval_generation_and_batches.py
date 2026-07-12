from __future__ import annotations

import collections
import unittest

from eval.batches import sample_batch
from eval.generators import FAMILY_IDS_BY_SPLIT, generate_objective_bank
from eval.grading import grade_answer, grade_batch, required_correct_count
from eval.schema import DatasetSplit, TaskCategory


class GeneratorTests(unittest.TestCase):
    def test_seeded_generation_is_reproducible(self) -> None:
        first = generate_objective_bank(DatasetSplit.BLIND, seed=42, per_family=3)
        second = generate_objective_bank(DatasetSplit.BLIND, seed=42, per_family=3)
        self.assertEqual(first, second)
        self.assertNotEqual(first, generate_objective_bank(DatasetSplit.BLIND, seed=43, per_family=3))

    def test_families_are_disjoint_across_splits(self) -> None:
        family_sets = list(FAMILY_IDS_BY_SPLIT.values())
        for index, left in enumerate(family_sets):
            for right in family_sets[index + 1 :]:
                self.assertTrue(left.isdisjoint(right))

    def test_every_generated_gold_answer_passes(self) -> None:
        for split in (DatasetSplit.TRAIN, DatasetSplit.DEV, DatasetSplit.CAL, DatasetSplit.BLIND):
            for task in generate_objective_bank(split, seed=7, per_family=2):
                with self.subTest(split=split.value, task=task.task_id):
                    result = grade_answer(task, task.gold_answer or "")
                    self.assertTrue(result.rubric_pass, result.checks)

    def test_each_split_has_all_eight_categories(self) -> None:
        expected = set(TaskCategory)
        for split in (DatasetSplit.TRAIN, DatasetSplit.DEV, DatasetSplit.CAL, DatasetSplit.BLIND):
            with self.subTest(split=split.value):
                bank = generate_objective_bank(split, seed=11, per_family=1)
                self.assertEqual({task.category for task in bank}, expected)
                self.assertEqual(len({task.family_id for task in bank}), 8)


class BatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bank = generate_objective_bank(DatasetSplit.BLIND, seed=9, per_family=8)

    def test_default_batch_has_19_tasks_and_80_percent_gate(self) -> None:
        batch = sample_batch(self.bank, seed=123)
        self.assertEqual(len(batch.tasks), 19)
        self.assertEqual(batch.pass_k, 16)
        self.assertEqual(len({task.task_id for task in batch.tasks}), 19)
        counts = collections.Counter(task.category for task in batch.tasks)
        self.assertEqual(set(counts), set(TaskCategory))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_calibration_split_samples_a_balanced_19_task_batch(self) -> None:
        bank = generate_objective_bank(DatasetSplit.CAL, seed=2, per_family=4)
        batch = sample_batch(bank, seed=8)
        counts = collections.Counter(task.category for task in batch.tasks)
        self.assertEqual(set(counts), set(TaskCategory))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_variable_batch_size_and_override(self) -> None:
        batch = sample_batch(self.bank, size=7, seed=4, pass_k=5)
        self.assertEqual(len(batch.tasks), 7)
        self.assertEqual(batch.pass_k, 5)
        self.assertEqual(required_correct_count(7), 6)

    def test_batch_report_separates_verified_and_review_needed(self) -> None:
        batch = sample_batch(self.bank, size=8, seed=5)
        answers = {task.task_id: task.gold_answer or "" for task in batch.tasks}
        score = grade_batch(batch.tasks, answers)
        self.assertEqual(score.rubric_pass_count, 8)
        self.assertEqual(score.verified_correct_count, 0)
        self.assertEqual(score.review_needed_count, 8)
        self.assertEqual(score.verified_incorrect_count, 0)
        self.assertTrue(score.possible_pass)
        self.assertFalse(score.confirmed_pass)


if __name__ == "__main__":
    unittest.main()

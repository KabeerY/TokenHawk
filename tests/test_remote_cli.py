from __future__ import annotations

import pytest

from eval.generators import generate_objective_bank
from eval.schema import DatasetSplit, TaskCategory
from scripts.run_remote_experiment import _select_tasks


def _dev_tasks():
    return generate_objective_bank(DatasetSplit.DEV, seed=9, per_family=2)


def test_balanced_selection_covers_every_available_category_reproducibly():
    tasks = _dev_tasks()
    first = _select_tasks(tasks, balanced_limit=9, sample_seed=17)
    second = _select_tasks(tasks, balanced_limit=9, sample_seed=17)
    assert tuple(task.task_id for task in first) == tuple(task.task_id for task in second)
    counts = {category: sum(task.category is category for task in first) for category in TaskCategory}
    assert set(counts.values()) == {1, 2}


def test_category_filter_builds_a_balanced_hybrid_residue_sample():
    categories = (
        TaskCategory.FACTUAL,
        TaskCategory.SENTIMENT,
        TaskCategory.SUMMARY,
        TaskCategory.NER,
    )
    selected = _select_tasks(
        _dev_tasks(), categories=categories, balanced_limit=8, sample_seed=4
    )
    assert {task.category for task in selected} == set(categories)
    assert all(sum(task.category is category for task in selected) == 2 for category in categories)


def test_selection_rejects_ambiguous_or_unrepresentative_requests():
    tasks = _dev_tasks()
    with pytest.raises(ValueError):
        _select_tasks(tasks, limit=2, balanced_limit=2)
    with pytest.raises(ValueError):
        _select_tasks(tasks, balanced_limit=7)
    with pytest.raises(ValueError):
        _select_tasks(
            tasks,
            categories=(TaskCategory.CODE, TaskCategory.CODE),
        )

from __future__ import annotations

import json

import pytest

from eval.batches import build_disjoint_batches
from eval.generators import generate_objective_bank
from eval.schema import DatasetSplit, TaskCategory
from eval.seal import seal_evaluation_suite


def test_disjoint_blind_batches_are_balanced_and_complete():
    bank = generate_objective_bank(DatasetSplit.BLIND, seed=19, per_family=48)
    batches = build_disjoint_batches(bank, batch_count=20, size=19, seed=19)
    ids = [task.task_id for batch in batches for task in batch.tasks]
    assert len(ids) == 380
    assert len(ids) == len(set(ids))
    assert all(batch.pass_k == 16 for batch in batches)
    category_counts = {category: 0 for category in TaskCategory}
    for batch in batches:
        seen = {task.category for task in batch.tasks}
        assert seen == set(TaskCategory)
        for task in batch.tasks:
            category_counts[task.category] += 1
    assert max(category_counts.values()) - min(category_counts.values()) <= 1


def test_seal_is_atomic_versioned_and_refuses_overwrite(tmp_path):
    target = tmp_path / "suite-v1"
    result = seal_evaluation_suite(target)
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["dev"] == 160
    assert manifest["counts"]["cal"] == 160
    assert manifest["counts"]["blind"] == 384
    assert manifest["counts"]["blind_tasks_used"] == 380
    assert set(manifest["files"]) == {
        "public-regression-v1.json",
        "train-v1.json",
        "dev-v1.json",
        "cal-v1.json",
        "blind-v1.json",
        "blind-batches-v1.json",
    }
    with pytest.raises(FileExistsError):
        seal_evaluation_suite(target)

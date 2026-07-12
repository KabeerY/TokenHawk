"""Reproducible variable-size whole-batch sampling."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from .grading import required_correct_count
from .schema import DatasetSplit, EvalTask


@dataclass(frozen=True)
class EvalBatch:
    batch_id: str
    split: DatasetSplit
    tasks: tuple[EvalTask, ...]
    pass_rate: float
    pass_k: int


def sample_batch(
    tasks: Iterable[EvalTask],
    *,
    size: int = 19,
    seed: int = 0,
    pass_rate: float = 0.80,
    pass_k: int | None = None,
) -> EvalBatch:
    source = tuple(tasks)
    if not source:
        raise ValueError("cannot sample from an empty task bank")
    splits = {task.split for task in source}
    if len(splits) != 1:
        raise ValueError("a batch source must contain exactly one split")
    if not 1 <= size <= len(source):
        raise ValueError("size must be between one and the bank size")
    ids = [task.task_id for task in source]
    if len(ids) != len(set(ids)):
        raise ValueError("task bank contains duplicate IDs")
    rng = random.Random(seed)
    by_category: dict[str, list[EvalTask]] = {}
    for task in source:
        by_category.setdefault(task.category.value, []).append(task)
    for items in by_category.values():
        rng.shuffle(items)
    categories = sorted(by_category)
    rng.shuffle(categories)
    chosen: list[EvalTask] = []
    while len(chosen) < size:
        progressed = False
        for category in categories:
            if by_category[category] and len(chosen) < size:
                chosen.append(by_category[category].pop())
                progressed = True
        if not progressed:
            raise RuntimeError("task bank exhausted unexpectedly")
    rng.shuffle(chosen)
    split = next(iter(splits))
    threshold = required_correct_count(size, pass_rate, pass_k)
    return EvalBatch(f"{split.value}-n{size}-s{seed}", split, tuple(chosen), pass_rate, threshold)


def build_disjoint_batches(
    tasks: Iterable[EvalTask],
    *,
    batch_count: int = 20,
    size: int = 19,
    seed: int = 0,
    pass_rate: float = 0.80,
    pass_k: int | None = None,
) -> tuple[EvalBatch, ...]:
    """Build balanced batches without reusing any task.

    Category extras rotate deterministically. With eight categories, size 19,
    and twenty batches, every category appears 47 or 48 times.
    """

    source = tuple(tasks)
    if batch_count < 1:
        raise ValueError("batch_count must be positive")
    if size < 1:
        raise ValueError("size must be positive")
    if len(source) < batch_count * size:
        raise ValueError("task bank is too small for disjoint batches")
    splits = {task.split for task in source}
    if len(splits) != 1:
        raise ValueError("a batch source must contain exactly one split")
    ids = [task.task_id for task in source]
    if len(ids) != len(set(ids)):
        raise ValueError("task bank contains duplicate IDs")

    rng = random.Random(seed)
    by_category: dict[str, list[EvalTask]] = {}
    for task in source:
        by_category.setdefault(task.category.value, []).append(task)
    categories = sorted(by_category)
    if size < len(categories):
        raise ValueError("batch size cannot cover every category")
    for items in by_category.values():
        rng.shuffle(items)

    base, extra_count = divmod(size, len(categories))
    required: dict[str, int] = {category: base * batch_count for category in categories}
    for batch_index in range(batch_count):
        start = (batch_index * extra_count) % len(categories)
        for offset in range(extra_count):
            required[categories[(start + offset) % len(categories)]] += 1
    shortages = {
        category: count - len(by_category[category])
        for category, count in required.items()
        if len(by_category[category]) < count
    }
    if shortages:
        raise ValueError(f"insufficient category coverage: {shortages}")

    threshold = required_correct_count(size, pass_rate, pass_k)
    split = next(iter(splits))
    batches: list[EvalBatch] = []
    for batch_index in range(batch_count):
        start = (batch_index * extra_count) % len(categories)
        extras = {
            categories[(start + offset) % len(categories)]
            for offset in range(extra_count)
        }
        chosen: list[EvalTask] = []
        for category in categories:
            take = base + int(category in extras)
            chosen.extend(by_category[category].pop() for _ in range(take))
        rng.shuffle(chosen)
        batches.append(
            EvalBatch(
                batch_id=f"{split.value}-n{size}-b{batch_index:02d}-s{seed}",
                split=split,
                tasks=tuple(chosen),
                pass_rate=pass_rate,
                pass_k=threshold,
            )
        )
    return tuple(batches)

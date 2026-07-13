"""Run a balanced local-model probe on non-deterministic task categories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.providers import BatchAnswerProvider
from app.strategy import build_provider
from app.telemetry import Telemetry
from eval.schema import TaskCategory
from experiments.runner import (
    BenchmarkConfig,
    load_eval_tasks,
    run_benchmark,
    write_benchmark_artifact,
)


_DEFAULT_CATEGORIES = (
    TaskCategory.FACTUAL,
    TaskCategory.SENTIMENT,
    TaskCategory.SUMMARY,
    TaskCategory.NER,
    TaskCategory.CODE,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--offset-per-category", type=int, default=0)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=[category.value for category in TaskCategory],
        default=[category.value for category in _DEFAULT_CATEGORIES],
    )
    parser.add_argument("--timeout-seconds", type=float, default=555.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.per_category <= 20:
        raise SystemExit("--per-category must be in [1, 20]")
    if not 0 <= args.offset_per_category <= 47:
        raise SystemExit("--offset-per-category must be in [0, 47]")
    tasks = load_eval_tasks(args.dataset)
    categories = tuple(TaskCategory(value) for value in args.categories)
    selected = tuple(
        task
        for category in categories
        for task in [item for item in tasks if item.category is category][
            args.offset_per_category : args.offset_per_category + args.per_category
        ]
    )
    if len(selected) != len(categories) * args.per_category:
        raise SystemExit("dataset does not contain enough tasks in every category")
    provider = build_provider(telemetry=Telemetry())
    if not isinstance(provider, BatchAnswerProvider):
        raise SystemExit("configured provider is not batch-capable")
    artifact = run_benchmark(
        selected,
        provider,
        config=BenchmarkConfig(
            timeout_seconds=args.timeout_seconds,
            include_task_records=True,
        ),
    )
    write_benchmark_artifact(args.output, artifact)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "task_count": len(selected),
                "coverage": artifact["coverage"]["rate"],
                "accuracy": artifact["overall"]["accuracy"],
                "duration_seconds": artifact["runtime"]["duration_seconds"],
                "categories": {
                    name: values["accuracy"]
                    for name, values in artifact["categories"].items()
                },
            },
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

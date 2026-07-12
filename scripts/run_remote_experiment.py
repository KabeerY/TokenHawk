"""Run one explicitly approved, budget-capped Fireworks development experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from app.fireworks import FireworksClient, RetryPolicy
from eval.batches import sample_batch
from eval.schema import EvalTask, TaskCategory
from experiments.budget import BudgetLedger
from experiments.remote import (
    GLOBAL_MAX_CALLS,
    GLOBAL_MAX_TOTAL_TOKENS,
    RemoteExperimentConfig,
    RemoteVariant,
    load_remote_eval_tasks,
    run_remote_experiment,
)
from experiments.runner import write_benchmark_artifact


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a Fireworks answer protocol on public/dev/cal tasks. "
            "The command refuses blind datasets and requires --execute."
        )
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--variant",
        choices=[variant.value for variant in RemoteVariant],
        required=True,
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("artifacts/experiments/fireworks-budget.jsonl"),
        help="append-only global call/token ledger",
    )
    parser.add_argument("--experiment-name", default="remote-dev")
    parser.add_argument("--run-max-calls", type=int, default=8)
    parser.add_argument("--run-max-total-tokens", type=int, default=20_000)
    parser.add_argument("--max-tokens-per-call", type=int, default=2048)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--benchmark-timeout-seconds", type=float, default=555.0)
    parser.add_argument("--pass-rate", type=float, default=0.80)
    parser.add_argument("--pass-k", type=int)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--limit",
        type=int,
        help="use only the first N selected tasks (mainly for deterministic debugging)",
    )
    selection.add_argument(
        "--balanced-limit",
        type=int,
        help="sample N tasks reproducibly while balancing the selected categories",
    )
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=[category.value for category in TaskCategory],
        help="restrict the experiment to these task categories before sampling",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="required acknowledgement that this command will spend Fireworks tokens",
    )
    return parser


def _select_tasks(
    tasks: tuple[EvalTask, ...],
    *,
    categories: tuple[TaskCategory, ...] = (),
    limit: int | None = None,
    balanced_limit: int | None = None,
    sample_seed: int = 0,
) -> tuple[EvalTask, ...]:
    if limit is not None and balanced_limit is not None:
        raise ValueError("--limit and --balanced-limit are mutually exclusive")
    if len(categories) != len(set(categories)):
        raise ValueError("--categories must not contain duplicates")
    selected = (
        tuple(task for task in tasks if task.category in set(categories))
        if categories
        else tasks
    )
    if not selected:
        raise ValueError("category selection produced an empty dataset")
    if limit is not None:
        if isinstance(limit, bool) or not 1 <= limit <= len(selected):
            raise ValueError("--limit must be between 1 and the selected dataset size")
        return selected[:limit]
    if balanced_limit is not None:
        if (
            isinstance(balanced_limit, bool)
            or not 1 <= balanced_limit <= len(selected)
        ):
            raise ValueError(
                "--balanced-limit must be between 1 and the selected dataset size"
            )
        distinct_categories = {task.category for task in selected}
        if balanced_limit < len(distinct_categories):
            raise ValueError(
                "--balanced-limit must be at least the selected category count"
            )
        return sample_batch(
            selected,
            size=balanced_limit,
            seed=sample_seed,
        ).tasks
    return selected


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not args.execute:
            raise ValueError("live remote experiments require --execute")
        tasks = load_remote_eval_tasks(args.dataset)
        categories = tuple(TaskCategory(value) for value in (args.categories or ()))
        tasks = _select_tasks(
            tasks,
            categories=categories,
            limit=args.limit,
            balanced_limit=args.balanced_limit,
            sample_seed=args.sample_seed,
        )

        ledger = BudgetLedger(
            args.ledger,
            max_calls=GLOBAL_MAX_CALLS,
            max_total_tokens=GLOBAL_MAX_TOTAL_TOKENS,
        )
        config = RemoteExperimentConfig(
            experiment_name=args.experiment_name,
            model=args.model,
            variant=RemoteVariant(args.variant),
            max_calls=args.run_max_calls,
            max_total_tokens=args.run_max_total_tokens,
            max_tokens_per_call=args.max_tokens_per_call,
            timeout_seconds=args.timeout_seconds,
            benchmark_timeout_seconds=args.benchmark_timeout_seconds,
            pass_rate=args.pass_rate,
            pass_k=args.pass_k,
        )
        # Retries are disabled deliberately: one harness budget check and one
        # ledger event correspond to exactly one HTTP transport attempt.
        client = FireworksClient(retry_policy=RetryPolicy(max_retries=0))
        artifact = run_remote_experiment(
            tasks,
            client=client,
            ledger=ledger,
            config=config,
        )
        write_benchmark_artifact(args.output, artifact)
        remote = artifact["remote_experiment"]
        usage = remote["usage"]
        print(
            json.dumps(
                {
                    "status": "ok",
                    "variant": remote["variant"],
                    "calls": usage["calls"],
                    "total_tokens": usage["total_tokens"],
                    "accuracy": artifact["overall"]["accuracy"],
                    "batch_pass": artifact["gate"]["batch_pass"],
                },
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as exc:
        # Error messages can embed dataset paths, proxy responses, prompts, or
        # credentials.  Only the exception class crosses the CLI boundary.
        print(
            json.dumps(
                {"status": "error", "error_type": type(exc).__name__},
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

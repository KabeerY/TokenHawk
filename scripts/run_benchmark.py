"""Run one TokenHawk provider against a local development/calibration set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from app.providers import BatchAnswerProvider
from app.strategy import build_provider
from app.telemetry import Telemetry
from experiments.runner import (
    BenchmarkConfig,
    BenchmarkError,
    load_eval_tasks,
    run_benchmark,
    write_benchmark_artifact,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the configured in-process TokenHawk provider."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="EvalTask JSONL or sealed development/calibration JSON file",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=555.0)
    parser.add_argument("--pass-rate", type=float, default=0.80)
    parser.add_argument("--pass-k", type=int)
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="omit per-task IDs and check outcomes from the artifact",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        tasks = load_eval_tasks(args.dataset)
        provider = build_provider(telemetry=Telemetry())
        if not isinstance(provider, BatchAnswerProvider):
            raise BenchmarkError(
                "configured strategy is not a batch provider; select local, remote, or hybrid"
            )
        config = BenchmarkConfig(
            timeout_seconds=args.timeout_seconds,
            pass_rate=args.pass_rate,
            pass_k=args.pass_k,
            include_task_records=not args.aggregate_only,
        )
        artifact = run_benchmark(tasks, provider, config=config)
        write_benchmark_artifact(args.output, artifact)
        # Print only safe aggregate results, never prompts or answers.
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "accuracy": artifact["overall"]["accuracy"],
                    "coverage": artifact["coverage"]["rate"],
                    "batch_pass": artifact["gate"]["batch_pass"],
                    "duration_seconds": artifact["runtime"]["duration_seconds"],
                },
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as exc:
        # Preserve the same log hygiene as the runtime: messages may contain
        # paths, endpoints, prompts, or provider response fragments.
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

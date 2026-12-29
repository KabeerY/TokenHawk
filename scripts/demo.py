"""Run the hybrid pipeline with a non-networking preview at the cloud boundary."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Sequence

from app.config import RuntimeConfig
from app.deterministic import solve_deterministic
from app.io import ContractError, Result, Task
from app.protocols import build_indexed_natural_batch
from app.providers import BatchProviderContext
from app.runtime import run_batch
from app.strategy import HybridBatchProvider
from app.telemetry import Telemetry


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tasks.json"


class PreviewBatch:
    """Build the request locally and deliberately supply no model answers."""

    name = "offline_preview"

    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []

    def answer_batch(
        self, tasks: Sequence[Task], context: BatchProviderContext
    ) -> Sequence[Result]:
        request = build_indexed_natural_batch(tasks)
        self.batches.append(request.expected_task_ids)
        return ()


def preview(path: Path) -> dict:
    remote = PreviewBatch()
    events = Telemetry(stream=io.StringIO())
    provider = HybridBatchProvider(
        deterministic=lambda task: solve_deterministic(task.prompt),
        local_runtime=None,
        remote=remote,
        telemetry=events,
    )
    with TemporaryDirectory() as directory:
        config = RuntimeConfig(input_path=path, output_path=Path(directory) / "results.json")
        summary = run_batch(config, provider, telemetry=events)
        results = json.loads(config.output_path.read_text(encoding="utf-8"))

    deferred = {key for batch in remote.batches for key in batch}
    if summary.fallback_answers != len(deferred) or summary.deadline_fallbacks:
        raise RuntimeError("Unexpected fallback during preview")
    return {
        "local": summary.provider_answers,
        "deferred": summary.fallback_answers,
        "indexed_batches": remote.batches,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=EXAMPLE)
    parser.add_argument("--json", action="store_true", help="Print the full preview report")
    args = parser.parse_args(argv)
    try:
        report = preview(args.tasks)
    except (ContractError, OSError, RuntimeError) as exc:
        print(f"Preview failed: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    batches = report["indexed_batches"]
    deferred = {key for batch in batches for key in batch}
    print("TokenHawk | offline routing preview")
    for row in report["results"]:
        key = row["task_id"]
        if key in deferred:
            print(f"  DEFER  {key}")
        else:
            answer = row["answer"].replace("\n", "\n         ")
            print(f"  LOCAL  {key}  {answer}")
    for index, batch in enumerate(batches, 1):
        print(f"Indexed batch {index} (unsent): {', '.join(batch)}")
    print(f"{report['local']} local | {report['deferred']} deferred | 0 network calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

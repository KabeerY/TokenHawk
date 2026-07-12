"""Create immutable, versioned local evaluation artifacts."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .batches import build_disjoint_batches
from .fixtures import load_organizer_retired_tasks
from .generators import FAMILY_IDS_BY_SPLIT, generate_objective_bank
from .schema import DatasetSplit, EvalTask


SCHEMA_VERSION = 1
SUITE_VERSION = "v1"
DEFAULT_SEEDS = {
    DatasetSplit.TRAIN: 1103,
    DatasetSplit.DEV: 2207,
    DatasetSplit.CAL: 3301,
    DatasetSplit.BLIND: 4409,
}


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tasks_payload(tasks: tuple[EvalTask, ...]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tasks": [task.to_dict() for task in tasks],
    }


def seal_evaluation_suite(
    target: str | Path,
    *,
    seeds: dict[DatasetSplit, int] | None = None,
) -> Path:
    """Generate and atomically seal the first evaluation suite.

    The target must not already exist. This prevents silent regeneration of a
    supposedly blind set after results have been observed.
    """

    destination = Path(target)
    if destination.exists():
        raise FileExistsError(f"sealed suite already exists: {destination}")
    chosen_seeds = dict(DEFAULT_SEEDS if seeds is None else seeds)
    required_splits = {
        DatasetSplit.TRAIN,
        DatasetSplit.DEV,
        DatasetSplit.CAL,
        DatasetSplit.BLIND,
    }
    if set(chosen_seeds) != required_splits:
        raise ValueError("seeds must specify train, dev, cal, and blind")

    banks = {
        DatasetSplit.TRAIN: generate_objective_bank(
            DatasetSplit.TRAIN, seed=chosen_seeds[DatasetSplit.TRAIN], per_family=20
        ),
        DatasetSplit.DEV: generate_objective_bank(
            DatasetSplit.DEV, seed=chosen_seeds[DatasetSplit.DEV], per_family=20
        ),
        DatasetSplit.CAL: generate_objective_bank(
            DatasetSplit.CAL, seed=chosen_seeds[DatasetSplit.CAL], per_family=20
        ),
        DatasetSplit.BLIND: generate_objective_bank(
            DatasetSplit.BLIND, seed=chosen_seeds[DatasetSplit.BLIND], per_family=48
        ),
    }
    retired = load_organizer_retired_tasks()
    blind_batches = build_disjoint_batches(
        banks[DatasetSplit.BLIND], batch_count=20, size=19, seed=chosen_seeds[DatasetSplit.BLIND]
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        file_payloads: dict[str, bytes] = {
            "public-regression-v1.json": _json_bytes(_tasks_payload(retired)),
            "train-v1.json": _json_bytes(_tasks_payload(banks[DatasetSplit.TRAIN])),
            "dev-v1.json": _json_bytes(_tasks_payload(banks[DatasetSplit.DEV])),
            "cal-v1.json": _json_bytes(_tasks_payload(banks[DatasetSplit.CAL])),
            "blind-v1.json": _json_bytes(_tasks_payload(banks[DatasetSplit.BLIND])),
            "blind-batches-v1.json": _json_bytes(
                {
                    "schema_version": SCHEMA_VERSION,
                    "batches": [
                        {
                            "batch_id": batch.batch_id,
                            "task_ids": [task.task_id for task in batch.tasks],
                            "pass_rate": batch.pass_rate,
                            "pass_k": batch.pass_k,
                        }
                        for batch in blind_batches
                    ],
                }
            ),
        }
        for filename, content in file_payloads.items():
            path = temporary / filename
            with path.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "suite_version": SUITE_VERSION,
            "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": {split.value: chosen_seeds[split] for split in sorted(chosen_seeds, key=lambda x: x.value)},
            "counts": {
                "retired": len(retired),
                **{split.value: len(bank) for split, bank in banks.items()},
                "blind_batches": len(blind_batches),
                "blind_tasks_used": sum(len(batch.tasks) for batch in blind_batches),
            },
            "families": {
                split.value: sorted(FAMILY_IDS_BY_SPLIT[split])
                for split in sorted(FAMILY_IDS_BY_SPLIT, key=lambda x: x.value)
            },
            "files": {
                filename: {"sha256": _sha256(content), "bytes": len(content)}
                for filename, content in sorted(file_payloads.items())
            },
        }
        manifest_bytes = _json_bytes(manifest)
        with (temporary / "manifest.json").open("xb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(temporary, destination)
        return destination
    except Exception:
        for path in temporary.glob("*"):
            try:
                path.unlink()
            except OSError:
                pass
        try:
            temporary.rmdir()
        except OSError:
            pass
        raise


def public_manifest(sealed_suite: str | Path) -> dict[str, Any]:
    """Return the non-secret aggregate manifest for logging/commitment."""

    path = Path(sealed_suite) / "manifest.json"
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported sealed-suite manifest")
    return payload

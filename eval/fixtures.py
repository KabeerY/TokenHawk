"""Load immutable public/retired evaluation fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import EvalTask


_FIXTURE_DIR = Path(__file__).with_name("fixtures")


def load_fixture(name: str) -> tuple[EvalTask, ...]:
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError("fixture name must be a local .json filename")
    path = _FIXTURE_DIR / name
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported fixture schema in {path}")
    tasks = tuple(EvalTask.from_dict(item) for item in payload.get("tasks", ()))
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task IDs in {path}")
    return tasks


def load_organizer_retired_tasks() -> tuple[EvalTask, ...]:
    return load_fixture("organizer_retired_track1.json")

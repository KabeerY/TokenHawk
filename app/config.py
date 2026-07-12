"""Environment-backed runtime configuration.

The judged paths and ten-minute limit are defaults rather than values spread
through the runtime. Tests and local smoke runs can override them without a
.env file.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Mapping


class ConfigError(ValueError):
    """Raised when runtime configuration is internally inconsistent."""


def _parse_positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not math.isfinite(value) or not (value > 0):
        raise ConfigError(f"{name} must be greater than zero")
    return value


def _parse_nonnegative_float(
    env: Mapping[str, str], name: str, default: float
) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise ConfigError(f"{name} must be zero or greater")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Configuration needed before any answer provider is selected."""

    input_path: Path = Path("/input/tasks.json")
    output_path: Path = Path("/output/results.json")
    runtime_seconds: float = 600.0
    deadline_reserve_seconds: float = 45.0

    @property
    def work_budget_seconds(self) -> float:
        return self.runtime_seconds - self.deadline_reserve_seconds

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RuntimeConfig":
        source = os.environ if env is None else env
        runtime_seconds = _parse_positive_float(
            source, "TOKENHAWK_RUNTIME_SECONDS", 600.0
        )
        reserve_seconds = _parse_nonnegative_float(
            source, "TOKENHAWK_DEADLINE_RESERVE_SECONDS", 45.0
        )
        if reserve_seconds >= runtime_seconds:
            raise ConfigError(
                "TOKENHAWK_DEADLINE_RESERVE_SECONDS must be less than "
                "TOKENHAWK_RUNTIME_SECONDS"
            )

        input_path = Path(source.get("TOKENHAWK_INPUT_PATH", "/input/tasks.json"))
        output_path = Path(source.get("TOKENHAWK_OUTPUT_PATH", "/output/results.json"))
        if not input_path.name:
            raise ConfigError("TOKENHAWK_INPUT_PATH must name a file")
        if not output_path.name:
            raise ConfigError("TOKENHAWK_OUTPUT_PATH must name a file")

        return cls(
            input_path=input_path,
            output_path=output_path,
            runtime_seconds=runtime_seconds,
            deadline_reserve_seconds=reserve_seconds,
        )

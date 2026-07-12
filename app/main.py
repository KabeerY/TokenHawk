"""Container entry point for TokenHawk."""

from __future__ import annotations

import sys

from .config import ConfigError, RuntimeConfig
from .io import ContractError
from .runtime import run_batch
from .strategy import StrategyError, build_provider
from .telemetry import Telemetry


def main() -> int:
    telemetry = Telemetry()
    try:
        config = RuntimeConfig.from_env()
        provider = build_provider(telemetry=telemetry)
        run_batch(config, provider, telemetry=telemetry)
        return 0
    except (ConfigError, ContractError, StrategyError) as exc:
        telemetry.emit("run_failed", error_type=type(exc).__name__)
        return 2
    except Exception as exc:
        # Never log exception messages: dependency errors can echo prompts,
        # request bodies, headers, or environment-provided secrets.
        telemetry.emit("run_failed", error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())

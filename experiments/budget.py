"""Hard development-call budget for Fireworks experiments.

The ledger intentionally stores no prompts, answers, API keys, or endpoint URLs.
It is a development safety mechanism and is not copied into the runtime image.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from typing import Any, Iterator


class BudgetExceeded(RuntimeError):
    """Raised before an experiment would exceed an approved budget."""


@dataclass(frozen=True)
class BudgetUsage:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    provider_total_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.provider_total_tokens


class BudgetLedger:
    """Append-only, process-safe token/call ledger."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_calls: int = 48,
        max_total_tokens: int = 100_000,
    ) -> None:
        if max_calls < 0 or max_total_tokens < 0:
            raise ValueError("budgets must be non-negative")
        self.path = Path(path)
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens

    def usage(self) -> BudgetUsage:
        if not self.path.exists():
            return BudgetUsage(0, 0, 0)
        with self.path.open("r", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                return self._usage_from_lines(handle)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def assert_can_call(self, *, estimated_total_tokens: int = 0) -> BudgetUsage:
        if estimated_total_tokens < 0:
            raise ValueError("estimated_total_tokens must be non-negative")
        usage = self.usage()
        if usage.calls + 1 > self.max_calls:
            raise BudgetExceeded(
                f"call budget exhausted: {usage.calls}/{self.max_calls}"
            )
        if usage.total_tokens + estimated_total_tokens > self.max_total_tokens:
            raise BudgetExceeded(
                "token budget would be exceeded: "
                f"{usage.total_tokens}+{estimated_total_tokens}>"
                f"{self.max_total_tokens}"
            )
        return usage

    def record_call(
        self,
        *,
        experiment: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider_total_tokens: int | None = None,
        success: bool,
        mode: str = "",
    ) -> BudgetUsage:
        for name, value in (
            ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

        charged_total = (
            prompt_tokens + completion_tokens
            if provider_total_tokens is None
            else provider_total_tokens
        )
        if charged_total < prompt_tokens + completion_tokens:
            raise ValueError(
                "provider_total_tokens cannot be less than prompt plus completion"
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                before = self._usage_from_lines(handle)
                added_total = charged_total
                if before.calls + 1 > self.max_calls:
                    raise BudgetExceeded(
                        f"call budget exhausted: {before.calls}/{self.max_calls}"
                    )
                if before.total_tokens + added_total > self.max_total_tokens:
                    raise BudgetExceeded(
                        "recorded token budget would be exceeded: "
                        f"{before.total_tokens}+{added_total}>"
                        f"{self.max_total_tokens}"
                    )

                event: dict[str, Any] = {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "experiment": experiment,
                    "mode": mode,
                    "model": model,
                    "success": bool(success),
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": int(charged_total),
                }
                handle.seek(0, 2)
                handle.write(json.dumps(event, separators=(",", ":")) + "\n")
                handle.flush()
                return BudgetUsage(
                    calls=before.calls + 1,
                    prompt_tokens=before.prompt_tokens + prompt_tokens,
                    completion_tokens=before.completion_tokens
                    + completion_tokens,
                    provider_total_tokens=before.provider_total_tokens
                    + charged_total,
                )
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _usage_from_lines(lines: Iterator[str]) -> BudgetUsage:
        calls = prompt_tokens = completion_tokens = provider_total_tokens = 0
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid budget ledger line {line_number}") from exc
            event_prompt = int(event.get("prompt_tokens", 0))
            event_completion = int(event.get("completion_tokens", 0))
            event_total = int(
                event.get("total_tokens", event_prompt + event_completion)
            )
            if min(event_prompt, event_completion, event_total) < 0:
                raise ValueError(f"negative token count on ledger line {line_number}")
            if event_total < event_prompt + event_completion:
                raise ValueError(f"invalid total token count on ledger line {line_number}")
            calls += 1
            prompt_tokens += event_prompt
            completion_tokens += event_completion
            provider_total_tokens += event_total
        return BudgetUsage(
            calls, prompt_tokens, completion_tokens, provider_total_tokens
        )

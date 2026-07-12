"""Small JSON-lines telemetry sink for judge-safe stderr diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
from typing import IO, Any


_FORBIDDEN_FIELDS = {
    "answer",
    "api_key",
    "authorization",
    "content",
    "prompt",
    "secret",
    "token_value",
}


class Telemetry:
    """Emit bounded structured events without prompts, answers, or secrets.

    Runtime call sites intentionally log exception *types* rather than messages:
    third-party exception text can echo request bodies or credentials.
    """

    def __init__(self, stream: IO[str] | None = None) -> None:
        self._stream = sys.stderr if stream is None else stream

    def emit(self, event: str, **fields: Any) -> None:
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": str(event)[:80],
        }
        for key, value in fields.items():
            normalized_key = str(key).lower()
            if normalized_key in _FORBIDDEN_FIELDS:
                record[key] = "[redacted]"
                continue
            record[key] = self._safe_value(value)

        try:
            line = json.dumps(
                record,
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            line = json.dumps(
                {"event": "telemetry_serialization_error"}, separators=(",", ":")
            )
        try:
            self._stream.write(line + "\n")
            self._stream.flush()
        except (OSError, ValueError):
            # Diagnostics must never turn an otherwise recoverable task into a
            # whole-container failure.
            pass

    @staticmethod
    def _safe_value(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return value[:160]
        return type(value).__name__

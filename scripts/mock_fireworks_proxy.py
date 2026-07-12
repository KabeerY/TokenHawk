"""One-shot local OpenAI-compatible proxy double for Docker integration tests.

The server never stores prompts, headers, or request bodies.  Its optional
record contains only protocol shape, task IDs when present, and task count.
It performs no model inference and must never be used for quality benchmarks.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from typing import Any


_MAX_REQUEST_BYTES = 2 * 1024 * 1024


def _request_shape(payload: Any) -> tuple[str, tuple[str, ...], int, str]:
    if not isinstance(payload, dict):
        raise ValueError("request root must be an object")
    model = payload.get("model")
    messages = payload.get("messages")
    if not isinstance(model, str) or not model:
        raise ValueError("model missing")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages missing")
    user = messages[-1]
    if not isinstance(user, dict) or not isinstance(user.get("content"), str):
        raise ValueError("user content missing")
    content = user["content"]
    if not content.startswith("T="):
        raise ValueError("unsupported protocol")
    tasks = json.loads(content[2:])
    if isinstance(tasks, dict):
        ids = tuple(tasks)
        if not ids or any(not isinstance(prompt, str) for prompt in tasks.values()):
            raise ValueError("invalid natural task map")
        return "natural", ids, len(ids), model
    if isinstance(tasks, list):
        if not tasks or any(not isinstance(prompt, str) for prompt in tasks):
            raise ValueError("invalid indexed task list")
        return "indexed", (), len(tasks), model
    raise ValueError("unsupported task payload")


class _Handler(BaseHTTPRequestHandler):
    server_version = "TokenHawkMock/1"

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= _MAX_REQUEST_BYTES:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            mode, task_ids, task_count, model = _request_shape(payload)
            if mode == "natural":
                answer_payload: object = {
                    task_id: f"Mock remote answer for {task_id}."
                    for task_id in task_ids
                }
            else:
                answer_payload = [
                    f"Mock remote answer {index}." for index in range(task_count)
                ]
            content = json.dumps(answer_payload, separators=(",", ":"))
            body = json.dumps(
                {
                    "id": "mock-completion",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 111,
                        "completion_tokens": 22,
                        "total_tokens": 133,
                    },
                },
                separators=(",", ":"),
            ).encode("utf-8")
            record_path = getattr(self.server, "record_path", None)
            if isinstance(record_path, Path):
                record_path.parent.mkdir(parents=True, exist_ok=True)
                record_path.write_text(
                    json.dumps(
                        {
                            "path": self.path,
                            "mode": mode,
                            "task_ids": list(task_ids),
                            "task_count": task_count,
                            "model": model,
                        },
                        separators=(",", ":"),
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            body = b'{"error":"invalid request"}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("port must be in [1, 65535]")
    server = HTTPServer((args.host, args.port), _Handler)
    server.record_path = args.record  # type: ignore[attr-defined]
    server.timeout = 180
    server.handle_request()
    server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Development-only raw local completion inspector for a known eval task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.classify import Category
from app.local_llama import _SENTIMENT_SCHEMA, _SYSTEM_PROMPTS, UrllibJsonTransport
from experiments.runner import load_eval_tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("task_id")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    args = parser.parse_args()
    task = next(
        (item for item in load_eval_tasks(args.dataset) if item.task_id == args.task_id),
        None,
    )
    if task is None:
        raise SystemExit("unknown task ID")
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPTS[Category.SENTIMENT]},
            {"role": "user", "content": task.prompt},
        ],
        "temperature": 0,
        "top_p": 1,
        "top_k": 20,
        "seed": 1,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": _SENTIMENT_SCHEMA,
        "max_tokens": 100,
        "stream": False,
    }
    response = UrllibJsonTransport().post_json(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        payload,
        timeout=120,
    )
    print(json.dumps(response["choices"][0]["message"]["content"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

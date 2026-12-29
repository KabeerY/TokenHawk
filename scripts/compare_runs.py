"""Audit aggregate Fireworks counts from saved experiments without calling a model."""

import json
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "docs" / "data" / "paired-runs.json"


def totals(run: dict) -> tuple[int, int, int]:
    calls = run["calls"]
    if sum(call["tasks"] for call in calls) != run["tasks"]:
        raise ValueError("Incomplete batch")
    prompt = completion = 0
    for call in calls:
        usage = call["usage"]
        if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
            raise ValueError("Inconsistent usage")
        # A failed parse or render still consumes tokens.
        prompt += usage["prompt_tokens"]
        completion += usage["completion_tokens"]
    return prompt, completion, prompt + completion


def savings(baseline: dict, candidate: dict) -> int:
    for field in ("fingerprint_sha256", "tasks", "model"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"Unmatched {field}")
    return totals(baseline)[2] - totals(candidate)[2]


def main() -> None:
    runs = json.loads(DATA.read_text(encoding="utf-8"))
    print("Model                Protocol   Calls   Input  Output   Total  Rubric")
    for run in runs:
        prompt, completion, total = totals(run)
        model = run["model"].split("/")[-1]
        print(
            f"{model:20} {run['protocol']:10} {len(run['calls']):5} "
            f"{prompt:7} {completion:7} {total:7}  {run['rubric_passes']}/{run['tasks']}"
        )
    baseline, = (run for run in runs if run["protocol"] == "with_ids")
    indexed, = (
        run for run in runs
        if run["protocol"] == "indexed"
        and run["fingerprint_sha256"] == baseline["fingerprint_sha256"]
    )
    saved = savings(baseline, indexed)
    print(f"Indexed vs IDs: {saved} tokens saved ({saved / totals(baseline)[2]:.1%})")


if __name__ == "__main__":
    main()

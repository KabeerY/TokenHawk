"""Generate reproducible, family-separated JSONL files for the LoRA challenger."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from finetune.ner_sentiment_data import generate_ner_sentiment_records
from finetune.summary_code_data import generate_summary_code_records
from finetune.verification import verify_records


SEED = 20260713


def _json_line(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_split(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    payload = "".join(_json_line(record) + "\n" for record in records).encode("utf-8")
    path.write_bytes(payload)
    return {
        "path": path.name,
        "records": len(records),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def generate(*, smoke: bool = False) -> list[dict[str, Any]]:
    if smoke:
        records = generate_ner_sentiment_records(
            train_per_category=16,
            dev_per_category=4,
            cal_per_category=4,
            seed=SEED,
        )
        records += generate_summary_code_records(
            seed=SEED,
            counts={
                "train": {"summary": 8, "code": 8},
                "dev": {"summary": 4, "code": 4},
                "cal": {"summary": 4, "code": 4},
            },
        )
    else:
        records = generate_ner_sentiment_records(seed=SEED)
        records += generate_summary_code_records(seed=SEED)
    verify_records(records)
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("finetune/data"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    records = generate(smoke=args.smoke)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_records: dict[str, list[dict[str, Any]]] = {}
    files: dict[str, dict[str, Any]] = {}
    for split in ("train", "dev", "cal"):
        selected = [record for record in records if record["split"] == split]
        random.Random(f"{SEED}:{split}").shuffle(selected)
        split_records[split] = selected
        files[split] = _write_split(args.output_dir / f"{split}.jsonl", selected)

    verification = verify_records(records)
    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "smoke": bool(args.smoke),
        "record_count": len(records),
        "counts": {
            split: dict(
                sorted(Counter(record["category"] for record in selected).items())
            )
            for split, selected in split_records.items()
        },
        "files": files,
        "verification": verification,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (args.output_dir / "manifest.json").write_bytes(manifest_bytes)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

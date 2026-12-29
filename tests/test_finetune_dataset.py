from __future__ import annotations

import argparse
import json

import pytest

from finetune.generate_dataset import SEED, _write_split, generate
from finetune.train_unsloth import _training_rows, verify_upload
from finetune.verification import verify_records


def test_smoke_dataset_is_deterministic_unique_and_verified() -> None:
    records = generate(smoke=True)
    assert records == generate(smoke=True)
    report = verify_records(records)
    assert report["record_count"] == 80
    assert report["prompt_count"] == 80
    assert report["counts"]["train"] == {
        "code_generation": 8,
        "named_entity_recognition": 16,
        "sentiment_classification": 16,
        "summary_repair": 8,
    }


def test_verifier_rejects_a_tampered_gold_answer() -> None:
    records = generate(smoke=True)
    records[0]["messages"][2]["content"] = "incorrect"
    with pytest.raises(ValueError):
        verify_records(records)


def test_verifier_rejects_summary_signature_tampering() -> None:
    records = generate(smoke=True)
    summary = next(record for record in records if record["category"] == "summary_repair")
    summary["verification"]["template_signature"] = "summary:not-the-structure"
    with pytest.raises(ValueError, match="summary template signature"):
        verify_records(records)


def test_verifier_rejects_cross_split_code_structure_leakage() -> None:
    records = generate(smoke=True)
    train_code = next(
        record
        for record in records
        if record["split"] == "train" and record["category"] == "code_generation"
    )
    cal_code = next(
        record
        for record in records
        if record["split"] == "cal" and record["category"] == "code_generation"
    )
    leaked_family = train_code["verification"]["template_signature"].removeprefix("code:")
    cal_code["family"] = f"code_cal_{leaked_family}"
    cal_code["verification"]["template_signature"] = f"code:{leaked_family}"
    with pytest.raises(ValueError, match="templates leak"):
        verify_records(records)


def test_training_upload_requires_matching_manifest_hashes(tmp_path) -> None:
    records = generate(smoke=True)
    train = [record for record in records if record["split"] == "train"]
    dev = [record for record in records if record["split"] == "dev"]
    train_meta = _write_split(tmp_path / "train.jsonl", train)
    dev_meta = _write_split(tmp_path / "dev.jsonl", dev)
    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "files": {"train": train_meta, "dev": dev_meta},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    args = argparse.Namespace(
        train=tmp_path / "train.jsonl",
        dev=tmp_path / "dev.jsonl",
        manifest=None,
    )
    assert verify_upload(args)["seed"] == SEED

    (tmp_path / "train.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_upload(args)


def test_training_rows_strip_heterogeneous_verification_metadata(tmp_path) -> None:
    records = generate(smoke=True)
    code = next(record for record in records if record["category"] == "code_generation")
    sentiment = next(
        record for record in records if record["category"] == "sentiment_classification"
    )
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in (code, sentiment)) + "\n",
        encoding="utf-8",
    )

    rows = _training_rows(path)
    assert rows == [{"messages": code["messages"]}, {"messages": sentiment["messages"]}]

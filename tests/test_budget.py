from __future__ import annotations

import json

import pytest

from experiments.budget import BudgetExceeded, BudgetLedger


def test_records_only_metadata_and_accumulates_usage(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(path, max_calls=2, max_total_tokens=30)

    usage = ledger.record_call(
        experiment="E5",
        mode="natural",
        model="allowed-model",
        prompt_tokens=10,
        completion_tokens=5,
        success=True,
    )

    assert usage.calls == 1
    assert usage.total_tokens == 15
    event = json.loads(path.read_text(encoding="utf-8"))
    assert set(event) == {
        "time",
        "experiment",
        "mode",
        "model",
        "success",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }


def test_charges_provider_reported_total_when_it_includes_extra_tokens(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(path, max_calls=2, max_total_tokens=20)
    usage = ledger.record_call(
        experiment="E4",
        model="m",
        prompt_tokens=5,
        completion_tokens=3,
        provider_total_tokens=12,
        success=True,
    )
    assert usage.total_tokens == 12
    assert json.loads(path.read_text(encoding="utf-8"))["total_tokens"] == 12
    with pytest.raises(BudgetExceeded):
        ledger.assert_can_call(estimated_total_tokens=9)


def test_rejects_calls_and_tokens_beyond_budget(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", max_calls=1, max_total_tokens=10)
    ledger.record_call(
        experiment="E5",
        model="m",
        prompt_tokens=5,
        completion_tokens=5,
        success=True,
    )

    with pytest.raises(BudgetExceeded):
        ledger.assert_can_call()
    with pytest.raises(BudgetExceeded):
        ledger.record_call(
            experiment="E5",
            model="m",
            prompt_tokens=0,
            completion_tokens=0,
            success=False,
        )


def test_estimated_token_guard(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", max_calls=2, max_total_tokens=9)
    with pytest.raises(BudgetExceeded):
        ledger.assert_can_call(estimated_total_tokens=10)

import json
from pathlib import Path
import sys

import pytest

from app.deterministic import solve_deterministic
from eval.generators import generate_objective_bank
from eval.grading import grade_answer
from eval.schema import DatasetSplit
from eval.seal import DEFAULT_SEEDS, public_manifest, seal_evaluation_suite
from finetune import generate_dataset
from scripts import compare_runs


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_file_hashes_match_historical_manifest(tmp_path):
    expected = json.loads((ROOT / "eval/manifests/v1.json").read_text())
    actual = public_manifest(seal_evaluation_suite(tmp_path / "suite"))
    for manifest in (actual, expected):
        manifest.pop("sealed_at_utc")
    assert actual == expected


def test_pilot_rebuild_matches_saved_split_hashes(tmp_path, monkeypatch):
    expected = json.loads((ROOT / "finetune/pilot-manifest.json").read_text())
    monkeypatch.setattr(sys, "argv", ["generate_dataset", "--output-dir", str(tmp_path)])
    assert generate_dataset.main() == 0
    actual = json.loads((tmp_path / "manifest.json").read_text())
    actual.pop("verification")
    assert actual == expected


def test_paired_protocol_counts_include_failed_calls(capsys):
    runs = json.loads(compare_runs.DATA.read_text())
    kernel, = (run for run in runs if run["protocol"] == "hawkir")
    assert compare_runs.totals(kernel) == (1094, 837, 1931)
    assert {call["failure_stage"] for call in kernel["calls"]} == {None, "parse", "render"}
    code = [run for run in runs if run["tasks"] == 4]
    assert len({run["fingerprint_sha256"] for run in code}) == 1
    assert sorted(compare_runs.totals(run)[2] for run in code) == [492, 622]
    compare_runs.main()
    assert "174 tokens saved (17.3%)" in capsys.readouterr().out


def test_rejects_unmatched_comparison_or_inconsistent_usage():
    run = json.loads(compare_runs.DATA.read_text())[0]
    with pytest.raises(ValueError, match="fingerprint"):
        compare_runs.savings(run, dict(run, fingerprint_sha256="different"))
    run["calls"][0]["usage"]["total_tokens"] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        compare_runs.totals(run)


def test_deterministic_dev_coverage_and_rubric_regression():
    tasks = generate_objective_bank(
        DatasetSplit.DEV, seed=DEFAULT_SEEDS[DatasetSplit.DEV], per_family=20
    )
    solved = []
    for task in tasks:
        attempt = solve_deterministic(task.prompt)
        if attempt is not None and attempt.certified:
            assert grade_answer(task, attempt.answer).rubric_pass, task.task_id
            solved.append(task.category.value)
    assert len(tasks) == 160
    assert len(solved) >= 60
    assert {"mathematical_reasoning", "logical_reasoning", "code_debugging"} <= set(solved)

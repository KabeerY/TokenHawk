from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from app.io import Result, Task
from app.providers import BatchProviderContext
from eval.generators import generate_objective_bank
from eval.schema import DatasetSplit, EvalTask
from experiments.runner import (
    BenchmarkConfig,
    BenchmarkError,
    load_eval_tasks,
    run_benchmark,
    write_benchmark_artifact,
)


class GoldProvider:
    name = "gold_provider"

    def __init__(self, gold: dict[str, str]) -> None:
        self.gold = gold
        self.calls: list[tuple[str, ...]] = []

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> tuple[Result, ...]:
        self.calls.append(tuple(task.task_id for task in tasks))
        self.remaining = context.seconds_remaining()
        return tuple(Result(task.task_id, self.gold[task.task_id]) for task in tasks)


class CandidateProvider:
    name = "candidate_provider"

    def __init__(self, candidates: object) -> None:
        self.candidates = candidates

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> object:
        del tasks, context
        return self.candidates


class FailingProvider:
    name = "failing_provider"

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> tuple[Result, ...]:
        del tasks, context
        raise RuntimeError("PROVIDER_SECRET_MESSAGE")


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = tuple(
            generate_objective_bank(DatasetSplit.DEV, seed=9, per_family=1)
        )
        self.gold = {
            task.task_id: task.gold_answer or "" for task in self.tasks
        }

    def test_loads_jsonl_and_sealed_json_with_existing_eval_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jsonl = root / "dev.jsonl"
            jsonl.write_text(
                "\n".join(json.dumps(task.to_dict()) for task in self.tasks) + "\n",
                encoding="utf-8",
            )
            sealed = root / "dev.json"
            sealed.write_text(
                json.dumps({"schema_version": 1, "tasks": [task.to_dict() for task in self.tasks]}),
                encoding="utf-8",
            )
            self.assertEqual(load_eval_tasks(jsonl), self.tasks)
            self.assertEqual(load_eval_tasks(sealed), self.tasks)
            one_row = root / "one.jsonl"
            one_row.write_text(
                json.dumps(self.tasks[0].to_dict()) + "\n", encoding="utf-8"
            )
            self.assertEqual(load_eval_tasks(one_row), (self.tasks[0],))

    def test_rejects_duplicate_ids_and_invalid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text(
                json.dumps(self.tasks[0].to_dict())
                + "\n"
                + json.dumps(self.tasks[0].to_dict())
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(BenchmarkError):
                load_eval_tasks(path)
            path.write_text("{}\nnot-json\n", encoding="utf-8")
            with self.assertRaises(BenchmarkError):
                load_eval_tasks(path)

    def test_gold_provider_reports_accuracy_categories_dynamic_gate_and_runtime(self) -> None:
        provider = GoldProvider(self.gold)
        times = iter((100.0, 101.25))
        artifact = run_benchmark(
            self.tasks,
            provider,
            config=BenchmarkConfig(timeout_seconds=20),
            clock=lambda: next(times),
        )
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(artifact["coverage"]["rate"], 1.0)
        self.assertEqual(artifact["overall"]["accuracy"], 1.0)
        self.assertEqual(artifact["overall"]["accuracy_basis"], "rubric_pass_proxy")
        self.assertEqual(artifact["gate"]["required_correct"], 7)
        self.assertTrue(artifact["gate"]["batch_pass"])
        self.assertEqual(artifact["runtime"]["duration_seconds"], 1.25)
        self.assertEqual(len(artifact["categories"]), 8)
        for metrics in artifact["categories"].values():
            self.assertEqual(metrics["task_count"], 1)
            self.assertEqual(metrics["accuracy"], 1.0)
            self.assertEqual(metrics["coverage"], 1.0)

    def test_invalid_duplicate_and_unexpected_results_reduce_coverage(self) -> None:
        first, second = self.tasks[:2]
        candidates = (
            Result(first.task_id, self.gold[first.task_id]),
            Result(first.task_id, self.gold[first.task_id]),
            Result(second.task_id, self.gold[second.task_id]),
            Result("unexpected", "answer"),
            object(),
        )
        artifact = run_benchmark(self.tasks, CandidateProvider(candidates))
        self.assertEqual(artifact["coverage"]["answered_count"], 1)
        self.assertEqual(artifact["coverage"]["duplicate_result_count"], 1)
        self.assertEqual(artifact["coverage"]["unexpected_result_count"], 1)
        self.assertEqual(artifact["coverage"]["invalid_result_count"], 1)
        self.assertFalse(artifact["gate"]["batch_pass"])

    def test_default_artifact_omits_prompts_answers_and_exception_messages(self) -> None:
        task: EvalTask = replace(
            self.tasks[0],
            prompt="PROMPT_SECRET_SENTINEL",
            gold_answer="ANSWER_SECRET_SENTINEL",
        )
        artifact = run_benchmark((task,), FailingProvider())
        serialized = json.dumps(artifact)
        self.assertNotIn("PROMPT_SECRET_SENTINEL", serialized)
        self.assertNotIn("ANSWER_SECRET_SENTINEL", serialized)
        self.assertNotIn("PROVIDER_SECRET_MESSAGE", serialized)
        self.assertEqual(artifact["provider"]["error_type"], "RuntimeError")
        self.assertEqual(artifact["coverage"]["rate"], 0.0)

    def test_can_omit_task_records_and_write_atomic_json(self) -> None:
        artifact = run_benchmark(
            self.tasks,
            GoldProvider(self.gold),
            config=BenchmarkConfig(include_task_records=False),
        )
        self.assertNotIn("tasks", artifact)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "report.json"
            write_benchmark_artifact(output, artifact)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), artifact)


if __name__ == "__main__":
    unittest.main()

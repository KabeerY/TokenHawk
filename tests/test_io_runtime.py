from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from app.config import ConfigError, RuntimeConfig
from app.io import Result, Task
from app.providers import BatchProviderContext, ProviderContext
from app.runtime import run_batch
from app.telemetry import Telemetry


class SequenceClock:
    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def __call__(self) -> float:
        return next(self.values)


class EchoProvider:
    name = "echo"

    def answer(self, task: Task, context: ProviderContext) -> str:
        del context
        return f"answer:{task.task_id}"


class FailingProvider:
    name = "failing"

    def answer(self, task: Task, context: ProviderContext) -> str:
        del context
        if task.task_id.startswith("t2"):
            raise RuntimeError(
                "FIREWORKS_API_KEY=supersecret prompt=private-user-prompt"
            )
        return f"answer:{task.task_id}"


class CountingProvider:
    name = "counting"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def answer(self, task: Task, context: ProviderContext) -> str:
        del context
        self.calls.append(task.task_id)
        return f"answer:{task.task_id}"


class PreferredBatchProvider:
    name = "preferred_batch"

    def __init__(self) -> None:
        self.batch_calls = 0
        self.single_calls = 0

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> list[Result]:
        self.batch_calls += 1
        self.seen_count = context.task_count
        return [Result(task.task_id, f"batch:{task.task_id}") for task in tasks]

    def answer(self, task: Task, context: ProviderContext) -> str:
        del task, context
        self.single_calls += 1
        raise AssertionError("per-task interface must not be used when batch is available")


class PartialBatchProvider:
    name = "partial_batch"

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> list[Result]:
        del context
        return [
            Result(tasks[0].task_id, "valid batch answer"),
            Result(tasks[1].task_id, ""),
            Result(tasks[1].task_id, "duplicate must not win"),
            Result("unexpected-secret-id", "must be ignored"),
        ]


class FailingBatchProvider:
    name = "failing_batch"

    def answer_batch(
        self, tasks: tuple[Task, ...], context: BatchProviderContext
    ) -> list[Result]:
        del tasks, context
        raise RuntimeError("FIREWORKS_API_KEY=supersecret prompt=private-user-prompt")


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.input_path = root / "input" / "tasks.json"
        self.output_path = root / "output" / "results.json"
        self.input_path.parent.mkdir()
        self.input_path.write_text(
            json.dumps(
                [
                    {"task_id": "t1", "prompt": "Secret prompt one"},
                    {
                        "task_id": "t2-supersecret-private-user-prompt",
                        "prompt": "Secret prompt two",
                    },
                    {"task_id": "t3", "prompt": "Secret prompt three"},
                ]
            ),
            encoding="utf-8",
        )
        self.config = RuntimeConfig(
            input_path=self.input_path,
            output_path=self.output_path,
            runtime_seconds=10,
            deadline_reserve_seconds=2,
        )

    def test_run_writes_one_answer_for_every_task_in_order(self) -> None:
        summary = run_batch(self.config, EchoProvider(), telemetry=Telemetry(io.StringIO()))
        self.assertEqual(summary.task_count, 3)
        self.assertEqual(summary.provider_answers, 3)
        self.assertEqual(summary.fallback_answers, 0)
        self.assertEqual(
            json.loads(self.output_path.read_text(encoding="utf-8")),
            [
                {"task_id": "t1", "answer": "answer:t1"},
                {
                    "task_id": "t2-supersecret-private-user-prompt",
                    "answer": "answer:t2-supersecret-private-user-prompt",
                },
                {"task_id": "t3", "answer": "answer:t3"},
            ],
        )

    def test_provider_failure_is_isolated_and_telemetry_leaks_no_message(self) -> None:
        stderr = io.StringIO()
        summary = run_batch(
            self.config,
            FailingProvider(),
            telemetry=Telemetry(stderr),
        )
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(output[0]["answer"], "answer:t1")
        self.assertEqual(output[1]["answer"], "Unable to determine the answer.")
        self.assertEqual(output[2]["answer"], "answer:t3")
        self.assertEqual(summary.provider_answers, 2)
        self.assertEqual(summary.fallback_answers, 1)
        logs = stderr.getvalue()
        self.assertIn('"error_type":"RuntimeError"', logs)
        self.assertNotIn("supersecret", logs)
        self.assertNotIn("private-user-prompt", logs)
        self.assertNotIn("Secret prompt", logs)

    def test_deadline_reserve_skips_provider_for_remaining_tasks(self) -> None:
        # Calls: run start, t1 start, t1 finish, t2 start (past deadline),
        # t2 finish, t3 start (past deadline), t3 finish, run finish.
        clock = SequenceClock([0.0, 1.0, 2.0, 8.0, 8.1, 8.2, 8.3, 8.4])
        provider = CountingProvider()
        summary = run_batch(
            self.config,
            provider,
            telemetry=Telemetry(io.StringIO()),
            clock=clock,
        )
        self.assertEqual(provider.calls, ["t1"])
        self.assertEqual(summary.provider_answers, 1)
        self.assertEqual(summary.deadline_fallbacks, 2)
        self.assertEqual(summary.fallback_answers, 2)
        self.assertEqual(len(json.loads(self.output_path.read_text(encoding="utf-8"))), 3)

    def test_invalid_primary_and_fallback_answers_still_produce_schema(self) -> None:
        class BlankProvider:
            name = "blank"

            def answer(self, task: Task, context: ProviderContext) -> str:
                del task, context
                return ""

        summary = run_batch(
            self.config,
            BlankProvider(),
            fallback=BlankProvider(),
            telemetry=Telemetry(io.StringIO()),
        )
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(summary.fallback_answers, 3)
        self.assertTrue(all(item["answer"] == "Unable to determine the answer." for item in output))

    def test_batch_interface_is_preferred_and_full_success_is_preserved(self) -> None:
        provider = PreferredBatchProvider()
        summary = run_batch(
            self.config,
            provider,
            telemetry=Telemetry(io.StringIO()),
        )
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(provider.batch_calls, 1)
        self.assertEqual(provider.single_calls, 0)
        self.assertEqual(provider.seen_count, 3)
        self.assertEqual(summary.provider_answers, 3)
        self.assertEqual(summary.fallback_answers, 0)
        self.assertEqual(
            [item["answer"] for item in output],
            [
                "batch:t1",
                "batch:t2-supersecret-private-user-prompt",
                "batch:t3",
            ],
        )

    def test_partial_batch_falls_back_only_missing_or_invalid_entries(self) -> None:
        stderr = io.StringIO()
        summary = run_batch(
            self.config,
            PartialBatchProvider(),
            telemetry=Telemetry(stderr),
        )
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(output[0]["answer"], "valid batch answer")
        self.assertEqual(output[1]["answer"], "Unable to determine the answer.")
        self.assertEqual(output[2]["answer"], "Unable to determine the answer.")
        self.assertEqual(summary.provider_answers, 1)
        self.assertEqual(summary.fallback_answers, 2)
        self.assertIn('"error_type":"InvalidAnswer"', stderr.getvalue())
        self.assertIn('"error_type":"DuplicateTaskId"', stderr.getvalue())
        self.assertIn('"error_type":"UnexpectedTaskId"', stderr.getvalue())
        self.assertNotIn("unexpected-secret-id", stderr.getvalue())

    def test_batch_error_falls_back_all_tasks_without_leaking_message(self) -> None:
        stderr = io.StringIO()
        summary = run_batch(
            self.config,
            FailingBatchProvider(),
            telemetry=Telemetry(stderr),
        )
        output = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(summary.provider_answers, 0)
        self.assertEqual(summary.fallback_answers, 3)
        self.assertTrue(
            all(item["answer"] == "Unable to determine the answer." for item in output)
        )
        self.assertIn('"event":"batch_provider_error"', stderr.getvalue())
        self.assertIn('"error_type":"RuntimeError"', stderr.getvalue())
        self.assertNotIn("supersecret", stderr.getvalue())
        self.assertNotIn("private-user-prompt", stderr.getvalue())


class ConfigTests(unittest.TestCase):
    def test_environment_overrides_paths_and_deadline(self) -> None:
        config = RuntimeConfig.from_env(
            {
                "TOKENHAWK_INPUT_PATH": "/tmp/in.json",
                "TOKENHAWK_OUTPUT_PATH": "/tmp/out.json",
                "TOKENHAWK_RUNTIME_SECONDS": "300",
                "TOKENHAWK_DEADLINE_RESERVE_SECONDS": "25",
                "FIREWORKS_API_KEY": "must-not-be-read-or-logged",
            }
        )
        self.assertEqual(config.input_path, Path("/tmp/in.json"))
        self.assertEqual(config.output_path, Path("/tmp/out.json"))
        self.assertEqual(config.work_budget_seconds, 275)

    def test_rejects_reserve_that_consumes_entire_runtime(self) -> None:
        with self.assertRaises(ConfigError):
            RuntimeConfig.from_env(
                {
                    "TOKENHAWK_RUNTIME_SECONDS": "30",
                    "TOKENHAWK_DEADLINE_RESERVE_SECONDS": "30",
                }
            )

    def test_rejects_non_finite_runtime_values(self) -> None:
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                with self.assertRaises(ConfigError):
                    RuntimeConfig.from_env({"TOKENHAWK_RUNTIME_SECONDS": value})


if __name__ == "__main__":
    unittest.main()

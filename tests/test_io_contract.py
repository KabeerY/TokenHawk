from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from app.io import (
    ContractError,
    Result,
    Task,
    load_tasks,
    validate_results,
    write_results_atomic,
)


class InputContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "tasks.json"

    def write(self, payload: object) -> None:
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def test_loads_valid_tasks_in_input_order(self) -> None:
        self.write(
            [
                {"task_id": "t1", "prompt": "Question one?"},
                {"task_id": "t2", "prompt": "Question two?"},
            ]
        )
        self.assertEqual(
            load_tasks(self.path),
            [Task("t1", "Question one?"), Task("t2", "Question two?")],
        )

    def test_rejects_non_array_root(self) -> None:
        self.write({"task_id": "t1", "prompt": "Question?"})
        with self.assertRaisesRegex(ContractError, "root must be a JSON array"):
            load_tasks(self.path)

    def test_rejects_missing_extra_and_non_string_fields(self) -> None:
        invalid_payloads = [
            [{"task_id": "t1"}],
            [{"task_id": "t1", "prompt": "Question?", "category": "factual"}],
            [{"task_id": 1, "prompt": "Question?"}],
            [{"task_id": "t1", "prompt": []}],
            [{"task_id": " ", "prompt": "Question?"}],
            [{"task_id": "t1", "prompt": "  "}],
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                self.write(payload)
                with self.assertRaises(ContractError):
                    load_tasks(self.path)

    def test_rejects_duplicate_task_ids(self) -> None:
        self.write(
            [
                {"task_id": "same", "prompt": "One?"},
                {"task_id": "same", "prompt": "Two?"},
            ]
        )
        with self.assertRaisesRegex(ContractError, "duplicate task_id"):
            load_tasks(self.path)

    def test_rejects_nonstandard_json_constants(self) -> None:
        self.path.write_text(
            '[{"task_id":"t1","prompt":NaN}]', encoding="utf-8"
        )
        with self.assertRaisesRegex(ContractError, "non-standard JSON"):
            load_tasks(self.path)

    def test_rejects_duplicate_json_object_fields(self) -> None:
        self.path.write_text(
            '[{"task_id":"first","task_id":"second","prompt":"Question?"}]',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ContractError, "duplicate JSON object field"):
            load_tasks(self.path)


class OutputContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [Task("t1", "One?"), Task("t2", "Two?")]

    def test_rejects_duplicate_missing_and_unexpected_ids(self) -> None:
        invalid = [
            [Result("t1", "A"), Result("t1", "B")],
            [Result("t1", "A")],
            [Result("t1", "A"), Result("other", "B")],
        ]
        for results in invalid:
            with self.subTest(results=results):
                with self.assertRaises(ContractError):
                    validate_results(self.tasks, results)

    def test_rejects_blank_answers(self) -> None:
        with self.assertRaisesRegex(ContractError, "answer must be a non-empty string"):
            validate_results(self.tasks, [Result("t1", "A"), Result("t2", " ")])

    def test_atomic_writer_emits_exact_compact_schema_and_no_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "results.json"
            results = [Result("t1", "Alpha"), Result("t2", "Beta ✓")]
            write_results_atomic(destination, self.tasks, results)

            self.assertEqual(
                json.loads(destination.read_text(encoding="utf-8")),
                [
                    {"task_id": "t1", "answer": "Alpha"},
                    {"task_id": "t2", "answer": "Beta ✓"},
                ],
            )
            self.assertEqual(
                [path for path in destination.parent.iterdir() if path != destination],
                [],
            )

    def test_invalid_results_do_not_replace_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "results.json"
            destination.write_text("previous-valid-output", encoding="utf-8")
            with self.assertRaises(ContractError):
                write_results_atomic(
                    destination,
                    self.tasks,
                    [Result("t1", "Alpha")],
                )
            self.assertEqual(
                destination.read_text(encoding="utf-8"), "previous-valid-output"
            )


if __name__ == "__main__":
    unittest.main()

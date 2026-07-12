from __future__ import annotations

import json
import unittest

from app.io import Result, Task
from app.protocols import (
    KernelCategory,
    ProtocolError,
    build_compact_natural_batch,
    build_indexed_natural_batch,
    build_typed_kernel_batch,
    coerce_category,
    parse_kernel_answers,
    parse_natural_answers,
    parse_indexed_natural_answers,
)


class PromptBuilderTests(unittest.TestCase):
    def test_natural_batch_round_trips_unique_task_content_exactly(self) -> None:
        tasks = [
            Task('id:"one"', "  leading and trailing  \nline two ✓"),
            Task("id\n2", 'code ```python\nprint("T=\\\\")\n```'),
        ]
        grammar = {"type": "grammar", "grammar": 'root ::= "{}"'}
        prompt = build_compact_natural_batch(
            tasks,
            max_tokens=91,
            response_format=grammar,
        )

        self.assertEqual(prompt.expected_task_ids, ('id:"one"', "id\n2"))
        self.assertEqual(prompt.max_tokens, 91)
        self.assertIsNone(prompt.category)
        user_content = prompt.messages[1]["content"]
        self.assertTrue(user_content.startswith("T="))
        self.assertEqual(
            json.loads(user_content[2:]),
            {task.task_id: task.prompt for task in tasks},
        )
        self.assertEqual(prompt.response_format, grammar)

        # Builder owns a copy; later caller mutation cannot alter a request.
        grammar["grammar"] = "changed"
        self.assertEqual(prompt.response_format["grammar"], 'root ::= "{}"')

    def test_typed_prompt_supports_all_canonical_categories_and_aliases(self) -> None:
        tasks = [Task("t", "Question?")]
        for category in KernelCategory:
            with self.subTest(category=category.value):
                prompt = build_typed_kernel_batch(tasks, category, max_tokens=17)
                self.assertEqual(prompt.category, category)
                self.assertIn(category.value, prompt.messages[0]["content"])
                self.assertEqual(json.loads(prompt.messages[1]["content"][2:]), {"t": "Question?"})

        self.assertIs(coerce_category("ner"), KernelCategory.NER)
        self.assertIs(
            coerce_category("mathematical_reasoning"),
            KernelCategory.MATH,
        )

    def test_indexed_prompt_omits_ids_and_preserves_prompt_order_losslessly(self) -> None:
        tasks = [
            Task("long-secret-id-one", "  first\nquestion  "),
            Task("long-secret-id-two", 'code "quoted"'),
        ]
        prompt = build_indexed_natural_batch(tasks, max_tokens=77)
        self.assertEqual(prompt.expected_task_ids, tuple(task.task_id for task in tasks))
        self.assertNotIn("long-secret-id", prompt.messages[1]["content"])
        self.assertEqual(
            json.loads(prompt.messages[1]["content"][2:]),
            [task.prompt for task in tasks],
        )

    def test_builder_rejects_empty_duplicate_or_invalid_inputs(self) -> None:
        invalid_task_sets = [
            [],
            [Task("same", "one"), Task("same", "two")],
            [Task("t", "   ")],
        ]
        for tasks in invalid_task_sets:
            with self.subTest(tasks=tasks):
                with self.assertRaises(ProtocolError):
                    build_compact_natural_batch(tasks)

        for value in (0, -1, 8193, True, 1.5):
            with self.subTest(max_tokens=value):
                with self.assertRaises(ProtocolError):
                    build_compact_natural_batch([Task("t", "q")], max_tokens=value)  # type: ignore[arg-type]
        with self.assertRaises(ProtocolError):
            build_typed_kernel_batch([Task("t", "q")], "unknown")
        with self.assertRaises(ProtocolError):
            build_compact_natural_batch(
                [Task("t", "q")], response_format={"bad": object()}
            )


class NaturalResponseTests(unittest.TestCase):
    def test_parses_special_ids_and_restores_input_order(self) -> None:
        expected = ["second\nline", 'first"quoted']
        text = json.dumps(
            {
                'first"quoted': "answer one\nwith lines",
                "second\nline": "answer two",
            },
            ensure_ascii=False,
        )
        self.assertEqual(
            parse_natural_answers(text, expected),
            (
                Result("second\nline", "answer two"),
                Result('first"quoted', "answer one\nwith lines"),
            ),
        )

    def test_accepts_one_plain_or_json_code_fence(self) -> None:
        for text in ('```json\n{"t":"A"}\n```', '```\n{"t":"A"}\n```'):
            with self.subTest(text=text):
                self.assertEqual(parse_natural_answers(text, ["t"]), (Result("t", "A"),))

    def test_rejects_ambiguous_or_incomplete_answer_maps(self) -> None:
        invalid = [
            '{"t":"A","t":"B"}',
            '{"t":"A","extra":"B"}',
            "{}",
            '{"t":""}',
            '[{"t":"A"}]',
            '{"t":"A"} trailing',
            '```python\n{"t":"A"}\n```',
            '```json\n{"t":"A"}',
        ]
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(ProtocolError):
                    parse_natural_answers(text, ["t"])

    def test_indexed_response_restores_local_ids_by_position(self) -> None:
        self.assertEqual(
            parse_indexed_natural_answers(
                '["first answer","second\\nanswer"]', ["id-b", "id-a"]
            ),
            (Result("id-b", "first answer"), Result("id-a", "second\nanswer")),
        )

    def test_single_indexed_response_accepts_unambiguous_raw_answer(self) -> None:
        code = "```python\ndef second(xs):\n    return sorted(set(xs))[-2]\n```"
        self.assertEqual(
            parse_indexed_natural_answers(code, ["code-task"]),
            (Result("code-task", code),),
        )
        self.assertEqual(
            parse_indexed_natural_answers("A concise final answer.", ["fact"]),
            (Result("fact", "A concise final answer."),),
        )
        self.assertEqual(
            parse_indexed_natural_answers('"A JSON string answer"', ["fact"]),
            (Result("fact", "A JSON string answer"),),
        )

    def test_single_indexed_fallback_rejects_malformed_structure(self) -> None:
        for text in (
            '["unterminated',
            '{"answer":"wrong root"}',
            "```python\ndef f():\n    return 1",
            "```javascript\nfunction f() {}\n```",
        ):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                parse_indexed_natural_answers(text, ["task"])

        with self.assertRaises(ProtocolError):
            parse_indexed_natural_answers(
                "```python\ndef f():\n    return 1\n```",
                ["first", "second"],
            )

    def test_indexed_response_rejects_length_shape_and_blank_answers(self) -> None:
        for text, ids in (
            ('{"0":"answer"}', ["a"]),
            ('["only"]', ["a", "b"]),
            ('["", "ok"]', ["a", "b"]),
            ('[1]', ["a"]),
        ):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                parse_indexed_natural_answers(text, ids)
        with self.assertRaises(ProtocolError):
            parse_indexed_natural_answers('["ok"]', ["same", "same"])


class KernelResponseTests(unittest.TestCase):
    VALID = {
        KernelCategory.FACTUAL: {"f": ["Red, green, and blue are RGB primaries."], "r": "Displays add emitted light."},
        KernelCategory.MATH: {"a": "1,672 units", "w": "2400-888+800-640=1672"},
        KernelCategory.SENTIMENT: {"l": "Mixed", "p": ["device works"], "n": ["box damaged"]},
        KernelCategory.SUMMARY: {"a": "Sentence one. Sentence two."},
        KernelCategory.NER: {"e": [["PERSON", "Sundar Pichai"], ["DATE", "March 15 2023"]]},
        KernelCategory.DEBUG: {"b": "return x[0]", "a": "return max(x)", "x": "Use every element."},
        KernelCategory.LOGIC: {"a": "Sam owns the cat.", "v": [["Sam", "cat"]]},
        KernelCategory.CODE: {"c": "def second(xs):\n return sorted(set(xs))[-2]"},
    }

    def test_type_checks_every_category(self) -> None:
        for category, value in self.VALID.items():
            with self.subTest(category=category.value):
                answers = parse_kernel_answers(
                    json.dumps({"t": value}),
                    ["t"],
                    category,
                )
                self.assertEqual(len(answers), 1)
                self.assertEqual(answers[0].task_id, "t")
                self.assertEqual(answers[0].category, category)
                self.assertEqual(dict(answers[0].payload), value)

    def test_rejects_unknown_fields_labels_entities_and_wrong_shapes(self) -> None:
        invalid = [
            (KernelCategory.MATH, {"a": "1", "w": "1", "extra": "x"}),
            (KernelCategory.SENTIMENT, {"l": "Mostly good", "p": [], "n": []}),
            (KernelCategory.NER, {"e": [["PRODUCT", "Widget"]]}),
            (KernelCategory.LOGIC, {"a": "answer", "v": [["only one"]]}),
            (KernelCategory.CODE, {"c": ""}),
        ]
        for category, value in invalid:
            with self.subTest(category=category.value, value=value):
                with self.assertRaises(ProtocolError):
                    parse_kernel_answers(json.dumps({"t": value}), ["t"], category)


if __name__ == "__main__":
    unittest.main()

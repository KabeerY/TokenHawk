from __future__ import annotations

import pytest

from app.io import Result, Task
from app.kernel_render import (
    KernelRenderError,
    render_kernel_answer,
    render_kernel_answers,
    render_kernel_batch,
)
from app.protocols import KernelAnswer, KernelCategory


def kernel(
    category: KernelCategory,
    payload: dict[str, object],
    task_id: str = "t1",
) -> KernelAnswer:
    return KernelAnswer(task_id=task_id, category=category, payload=payload)


def test_factual_preserves_every_fact_and_relationship() -> None:
    answer = render_kernel_answer(
        kernel(
            KernelCategory.FACTUAL,
            {
                "f": ["The RGB primaries are red, green, and blue", "Displays emit light"],
                "r": "RGB therefore mixes additively, unlike pigment-based RYB",
            },
        )
    )

    assert answer == Result(
        "t1",
        "The RGB primaries are red, green, and blue. Displays emit light. "
        "RGB therefore mixes additively, unlike pigment-based RYB.",
    )


def test_math_preserves_final_units_and_work() -> None:
    answer = render_kernel_answer(
        kernel(
            KernelCategory.MATH,
            {"a": "1,672 units remain", "w": "2400 - 888 + 800 - 640 = 1672"},
        )
    )

    assert answer.answer == (
        "1,672 units remain. Work: 2400 - 888 + 800 - 640 = 1672."
    )


def test_sentiment_renders_both_polarities_in_one_sentence() -> None:
    answer = render_kernel_answer(
        kernel(
            KernelCategory.SENTIMENT,
            {
                "l": "Mixed",
                "p": ["the item worked perfectly", "support responded quickly"],
                "n": ["delivery was late", "the packaging was damaged"],
            },
        )
    )

    assert answer.answer.startswith("Mixed — positive evidence:")
    assert "the item worked perfectly" in answer.answer
    assert "support responded quickly" in answer.answer
    assert "delivery was late" in answer.answer
    assert "the packaging was damaged" in answer.answer
    assert answer.answer.endswith(".")


def test_summary_is_returned_verbatim() -> None:
    summary = "- Flexible work improves balance\n- Collaboration and boundaries remain difficult"
    answer = render_kernel_answer(
        kernel(KernelCategory.SUMMARY, {"a": summary})
    )
    assert answer.answer == summary


def test_ner_preserves_exact_spans_types_and_order() -> None:
    answer = render_kernel_answer(
        kernel(
            KernelCategory.NER,
            {
                "e": [
                    ["PERSON", "Sundar Pichai"],
                    ["DATE", "March 15 2023"],
                    ["ORGANIZATION", "Google"],
                    ["LOCATION", "Zurich"],
                    ["ORGANIZATION", "ETH Zurich"],
                ]
            },
        )
    )

    assert answer.answer == (
        "Sundar Pichai (PERSON); March 15 2023 (DATE); Google (ORGANIZATION); "
        "Zurich (LOCATION); ETH Zurich (ORGANIZATION)"
    )


def test_empty_ner_kernel_has_explicit_zero_entity_answer() -> None:
    answer = render_kernel_answer(kernel(KernelCategory.NER, {"e": []}))
    assert answer.answer == "No named entities."


def test_debug_includes_concise_explanation_and_complete_corrected_code() -> None:
    corrected = "def get_max(nums):\n    return max(nums)"
    answer = render_kernel_answer(
        kernel(
            KernelCategory.DEBUG,
            {
                "b": "def get_max(nums):\n    return nums[0]",
                "a": corrected,
                "x": "The original returned only the first element",
            },
        )
    )

    assert answer.answer == (
        "The original returned only the first element.\n\n"
        "```python\n"
        f"{corrected}\n"
        "```"
    )


def test_logic_omits_assignment_already_stated_by_direct_answer() -> None:
    answer = render_kernel_answer(
        kernel(
            KernelCategory.LOGIC,
            {
                "a": "Sam owns the cat",
                "v": [["Sam", "cat"], ["Jo", "dog"], ["Lee", "bird"]],
            },
        )
    )

    assert answer.answer == "Sam owns the cat. Assignments: Jo=dog; Lee=bird."


def test_logic_recognizes_compact_explicit_assignment_without_repeating_it() -> None:
    answer = render_kernel_answer(
        kernel(KernelCategory.LOGIC, {"a": "Sam=cat", "v": [["Sam", "cat"]]})
    )
    assert answer.answer == "Sam=cat."


def test_code_is_complete_raw_python_without_added_prose() -> None:
    code = (
        "def second_largest(nums):\n"
        "    values = sorted(set(nums))\n"
        "    if len(values) < 2:\n"
        "        raise ValueError('need two distinct values')\n"
        "    return values[-2]"
    )
    answer = render_kernel_answer(kernel(KernelCategory.CODE, {"c": code}))
    assert answer.answer == code


@pytest.mark.parametrize(
    ("category", "payload"),
    [
        (KernelCategory.FACTUAL, {"f": ["fact"], "r": "relation", "extra": 1}),
        (KernelCategory.SENTIMENT, {"l": "Mixed", "p": ["good"], "n": []}),
        (KernelCategory.NER, {"e": [["COMPANY", "Acme"]]}),
        (
            KernelCategory.DEBUG,
            {"b": "return nums[0]", "a": "return max(nums)", "x": "Use max"},
        ),
        (KernelCategory.CODE, {"c": "```python\ndef f(): pass\n```"}),
        (KernelCategory.SUMMARY, {"a": "unsafe\u0000text"}),
        (
            KernelCategory.LOGIC,
            {"a": "Sam owns the cat", "v": [["Sam", "cat"], ["sam", "cat"]]},
        ),
    ],
)
def test_malformed_unsafe_or_lossy_kernels_fail_closed(
    category: KernelCategory, payload: dict[str, object]
) -> None:
    with pytest.raises(KernelRenderError):
        render_kernel_answer(kernel(category, payload))


def test_non_string_payload_keys_raise_domain_error() -> None:
    with pytest.raises(KernelRenderError, match="field names"):
        render_kernel_answer(
            kernel(KernelCategory.SUMMARY, {"a": "answer", 1: "bad"})  # type: ignore[dict-item]
        )


def test_batch_preserves_kernel_order_and_validates_tasks_by_id() -> None:
    kernels = (
        kernel(
            KernelCategory.SUMMARY,
            {"a": "- One short point\n- Second brief point"},
            "summary",
        ),
        kernel(KernelCategory.CODE, {"c": "def identity(value):\n    return value"}, "code"),
    )
    # Task order deliberately differs from kernel order.
    tasks = (
        Task("code", "Write a Python function named identity(value)."),
        Task(
            "summary",
            "Summarize this in exactly two bullet points, each no longer than four words: text",
        ),
    )

    rendered = render_kernel_answers(kernels, tasks=tasks)

    assert [result.task_id for result in rendered] == ["summary", "code"]
    assert render_kernel_batch(kernels, tasks=tasks) == rendered


def test_surface_contract_violation_rejects_batch() -> None:
    kernels = (
        kernel(
            KernelCategory.SUMMARY,
            {"a": "Only one sentence."},
            "summary",
        ),
    )
    tasks = (
        Task("summary", "Summarize this in exactly two sentences: text"),
    )

    with pytest.raises(KernelRenderError, match="surface contract"):
        render_kernel_answers(kernels, tasks=tasks)


@pytest.mark.parametrize(
    ("kernels", "tasks", "message"),
    [
        (
            (
                kernel(KernelCategory.SUMMARY, {"a": "A"}, "same"),
                kernel(KernelCategory.SUMMARY, {"a": "B"}, "same"),
            ),
            None,
            "unique",
        ),
        (
            (kernel(KernelCategory.SUMMARY, {"a": "A"}, "a"),),
            (Task("b", "Summarize this: text"),),
            "mismatch",
        ),
    ],
)
def test_batch_rejects_ambiguous_ids(
    kernels: tuple[KernelAnswer, ...], tasks: tuple[Task, ...] | None, message: str
) -> None:
    with pytest.raises(KernelRenderError, match=message):
        render_kernel_answers(kernels, tasks=tasks)

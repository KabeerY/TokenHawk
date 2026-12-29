from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from app.contracts import extract_answer_contract
from app.validators import ValidationStatus, validate_answer
from finetune.summary_code_data import DEFAULT_COUNTS, generate_summary_code_records


def _assistant(record: dict) -> str:
    return record["messages"][-1]["content"]


def test_default_counts_ids_shapes_and_split_family_isolation() -> None:
    records = generate_summary_code_records()
    expected_total = sum(
        categories["summary"] + categories["code"]
        for categories in DEFAULT_COUNTS.values()
    )
    assert len(records) == expected_total == 256
    assert len({record["id"] for record in records}) == len(records)
    conversations = [
        tuple(message["content"] for message in record["messages"])
        for record in records
    ]
    assert len(conversations) == len(set(conversations))

    observed = Counter((record["split"], record["category"]) for record in records)
    for split, categories in DEFAULT_COUNTS.items():
        assert observed[(split, "summary_repair")] == categories["summary"]
        assert observed[(split, "code_generation")] == categories["code"]

    families: dict[str, set[str]] = defaultdict(set)
    for record in records:
        assert set(record) == {"id", "category", "family", "split", "messages", "verification"}
        assert [message["role"] for message in record["messages"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert record["verification"]["mechanically_verified"] is True
        families[record["split"]].add(record["family"])
    assert families["train"].isdisjoint(families["dev"])
    assert families["train"].isdisjoint(families["cal"])
    assert families["dev"].isdisjoint(families["cal"])


def test_summary_records_repair_a_real_surface_failure_and_keep_atoms() -> None:
    records = [
        record
        for record in generate_summary_code_records()
        if record["category"] == "summary_repair"
    ]
    kinds_seen: set[str] = set()
    for record in records:
        verification = record["verification"]
        contract = extract_answer_contract(verification["contract_text"])
        gold_report = validate_answer(_assistant(record), contract)
        draft_report = validate_answer(verification["failed_draft"], contract)
        assert not contract.issues
        assert gold_report.status is ValidationStatus.PASS
        assert draft_report.status is ValidationStatus.FAIL
        assert verification["gold_status"] == "pass"
        assert verification["failed_draft_status"] == "fail"
        assert record["messages"][1]["content"].startswith(verification["base_prompt"])
        assert "FORMAT REPAIR REQUIRED" in record["messages"][1]["content"]
        assert "FAILED DRAFT:" in record["messages"][1]["content"]
        for atom in verification["semantic_atoms"]:
            assert atom.casefold() in verification["source"].casefold()
            assert atom.casefold() in verification["failed_draft"].casefold()
            assert atom.casefold() in _assistant(record).casefold()
        kinds_seen.add(record["family"].rsplit("_", 1)[-1])

    # exact_words contains an underscore, so inspect contract coverage directly.
    contract_texts = {record["verification"]["contract_text"] for record in records}
    assert any("two sentences" in text for text in contract_texts)
    assert any("bullet points" in text and "at most" in text for text in contract_texts)
    assert any("numbered items" in text and "at most" in text for text in contract_texts)
    assert any("exactly 18 words" in text for text in contract_texts)


def test_summary_splits_use_substantively_different_structural_families() -> None:
    records = [
        record
        for record in generate_summary_code_records()
        if record["category"] == "summary_repair"
    ]
    signatures: dict[str, set[str]] = defaultdict(set)
    contracts: dict[str, set[tuple]] = defaultdict(set)
    for record in records:
        verification = record["verification"]
        signature = verification["structure_signature"]
        contract = extract_answer_contract(verification["contract_text"])
        signatures[record["split"]].add(signature)
        contracts[record["split"]].add(
            (
                contract.sentence_count,
                contract.bullet_count,
                contract.numbered_item_count,
                tuple((limit.kind, limit.count, limit.scope) for limit in contract.word_limits),
            )
        )
        assert record["family"] == f"summary_{signature}"
        assert not record["family"].startswith(f"summary_{record['split']}_")

    for left, right in (("train", "dev"), ("train", "cal"), ("dev", "cal")):
        assert signatures[left].isdisjoint(signatures[right])
        assert contracts[left].isdisjoint(contracts[right])


def test_every_code_gold_executes_all_serialized_tests() -> None:
    records = [
        record
        for record in generate_summary_code_records()
        if record["category"] == "code_generation"
    ]
    for record in records:
        verification = record["verification"]
        namespace: dict = {}
        exec(compile(_assistant(record), "<fine-tune-test>", "exec"), namespace, namespace)
        function = namespace[verification["function_name"]]
        assert verification["signature"] in record["messages"][1]["content"]
        assert "Edge cases:" in record["messages"][1]["content"]
        assert verification["edge_cases"]
        assert len(verification["tests"]) >= 3
        for case in verification["tests"]:
            actual = function(*deepcopy(case["args"]), **deepcopy(case["kwargs"]))
            assert actual == case["expected"]


def test_code_prompt_styles_include_hidden_style_spec_only_records() -> None:
    records = [
        record
        for record in generate_summary_code_records()
        if record["category"] == "code_generation"
    ]
    train_styles = {
        record["verification"]["prompt_style"]
        for record in records
        if record["split"] == "train"
    }
    assert train_styles == {"spec_only", "spec_with_examples"}
    for record in records:
        user = record["messages"][1]["content"]
        style = record["verification"]["prompt_style"]
        if record["split"] in {"dev", "cal"}:
            assert style == "spec_only"
        assert ("Verification examples:" in user) is (style == "spec_with_examples")
        # Tests stay available for mechanical validation even when hidden from
        # the model-facing prompt.
        assert len(record["verification"]["tests"]) >= 3


def test_code_training_avoids_known_held_out_algorithm_families() -> None:
    serialized = repr(generate_summary_code_records()).casefold()
    for forbidden in (
        "stable_unique",
        "dedupe-preserve-order",
        "rotate_right",
        "numeric_clamp",
        "inclusive_clamp",
        "def clamp(",
    ):
        assert forbidden not in serialized


def test_generation_is_deterministic_and_seeded() -> None:
    counts = {
        "train": {"summary": 5, "code": 7},
        "dev": {"summary": 2, "code": 3},
        "cal": {"summary": 2, "code": 3},
    }
    first = generate_summary_code_records(seed=11, counts=counts)
    assert first == generate_summary_code_records(seed=11, counts=counts)
    second = generate_summary_code_records(seed=12, counts=counts)
    assert [record["id"] for record in first] == [record["id"] for record in second]
    assert first != second
    assert len(first) == 22


@pytest.mark.parametrize(
    "counts",
    [
        {"unknown": {"summary": 1}},
        {"train": {"other": 1}},
        {"train": {"summary": -1}},
        {"train": {"code": True}},
    ],
)
def test_invalid_count_overrides_fail_closed(counts: dict) -> None:
    with pytest.raises(ValueError):
        generate_summary_code_records(counts=counts)


def test_zero_overrides_can_select_only_requested_records() -> None:
    records = generate_summary_code_records(
        counts={
            "train": {"summary": 1, "code": 1},
            "dev": {"summary": 0, "code": 0},
            "cal": {"summary": 0, "code": 0},
        }
    )
    assert [(record["split"], record["category"]) for record in records] == [
        ("train", "summary_repair"),
        ("train", "code_generation"),
    ]

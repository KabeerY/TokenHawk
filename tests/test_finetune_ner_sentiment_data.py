from __future__ import annotations

from collections import Counter, defaultdict
import json
import re

import pytest

from finetune.ner_sentiment_data import (
    DEFAULT_SEED,
    generate_ner_records,
    generate_ner_sentiment_records,
    generate_sentiment_records,
)
from finetune.verification import verify_records


EXPECTED_FIELDS = {"id", "category", "family", "split", "messages", "verification"}


def _assistant(record: dict) -> str:
    assert [message["role"] for message in record["messages"]] == [
        "system",
        "user",
        "assistant",
    ]
    return record["messages"][2]["content"]


def test_default_counts_shapes_ids_and_determinism() -> None:
    records = generate_ner_sentiment_records()
    assert len(records) == 512
    assert records == generate_ner_sentiment_records(seed=DEFAULT_SEED)
    assert records != generate_ner_sentiment_records(seed=DEFAULT_SEED + 1)
    assert all(set(record) == EXPECTED_FIELDS for record in records)
    assert len({record["id"] for record in records}) == len(records)

    counts = Counter((record["split"], record["category"]) for record in records)
    assert counts == {
        ("train", "named_entity_recognition"): 160,
        ("train", "sentiment_classification"): 160,
        ("dev", "named_entity_recognition"): 48,
        ("dev", "sentiment_classification"): 48,
        ("cal", "named_entity_recognition"): 48,
        ("cal", "sentiment_classification"): 48,
    }


def test_custom_counts_and_split_validation() -> None:
    records = generate_ner_sentiment_records(
        train_per_category=3,
        dev_per_category=2,
        cal_per_category=1,
        seed=9,
    )
    assert len(records) == 12
    assert Counter(record["split"] for record in records) == {
        "train": 6,
        "dev": 4,
        "cal": 2,
    }
    assert generate_ner_records("train", 0) == []
    assert generate_sentiment_records("cal", 0) == []
    with pytest.raises(ValueError):
        generate_ner_records("blind", 1)
    with pytest.raises(ValueError):
        generate_sentiment_records("train", -1)
    with pytest.raises(ValueError):
        generate_sentiment_records("train", True)


def test_families_and_prompts_are_isolated_across_splits() -> None:
    records = generate_ner_sentiment_records()
    families: dict[str, set[str]] = defaultdict(set)
    prompts: dict[str, set[str]] = defaultdict(set)
    signatures: dict[str, set[str]] = defaultdict(set)
    for record in records:
        families[record["split"]].add(record["family"])
        prompts[record["split"]].add(record["messages"][1]["content"])
        signatures[record["split"]].add(record["verification"]["template_signature"])
        assert not any(marker in record["family"] for marker in ("_train_", "_dev_", "_cal_"))
    for left, right in (("train", "dev"), ("train", "cal"), ("dev", "cal")):
        assert families[left].isdisjoint(families[right])
        assert prompts[left].isdisjoint(prompts[right])
        assert signatures[left].isdisjoint(signatures[right])


def _signature(source: str, slots: list[tuple[int, int, str]]) -> str:
    cursor = 0
    pieces = []
    for start, end, label in sorted(slots):
        assert start >= cursor
        pieces.extend((source[cursor:start], "{" + label + "}"))
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


def test_ner_gold_is_exact_complete_and_duplicate_free() -> None:
    records = [
        record
        for record in generate_ner_sentiment_records()
        if record["category"] == "named_entity_recognition"
    ]
    nested_splits = set()
    allowed_org_suffixes = ("Labs", "Institute", "Foundation", "University", "Agency")
    for record in records:
        verification = record["verification"]
        assert verification["kind"] == "ner_exact_spans"
        assert verification["allow_extras"] is False
        assert verification["allow_duplicates"] is False
        source = verification["source"]
        entities = verification["entities"]
        assert entities
        assert len({(item["text"], item["type"], item["start"], item["end"]) for item in entities}) == len(entities)
        assert all(source[item["start"] : item["end"]] == item["text"] for item in entities)
        assert all(item["type"] in {"PERSON", "ORGANIZATION", "LOCATION", "DATE"} for item in entities)
        expected = "; ".join(f"{item['type']}: {item['text']}" for item in entities)
        assert _assistant(record) == expected
        parsed = re.findall(
            r"(?:^|; )(PERSON|ORGANIZATION|LOCATION|DATE): ([^;]+)", expected
        )
        assert parsed == [(item["type"], item["text"]) for item in entities]
        assert verification["template_signature"] == _signature(
            source,
            [(item["start"], item["end"], item["type"]) for item in entities],
        )
        organizations = [item["text"] for item in entities if item["type"] == "ORGANIZATION"]
        locations = [item["text"] for item in entities if item["type"] == "LOCATION"]
        assert organizations
        assert all(org.endswith(allowed_org_suffixes) for org in organizations)
        assert all(not org.endswith(("Forum", "Conference", "Summit")) for org in organizations)
        if any(location in org for location in locations for org in organizations):
            nested_splits.add(record["split"])
    assert nested_splits == {"train", "dev", "cal"}


def test_sentiment_json_covers_every_declared_polarity_atom() -> None:
    records = [
        record
        for record in generate_ner_sentiment_records()
        if record["category"] == "sentiment_classification"
    ]
    labels = Counter()
    for record in records:
        verification = record["verification"]
        assert verification["kind"] == "sentiment_atoms"
        assert verification["require_all_atoms"] is True
        payload = json.loads(_assistant(record))
        assert list(payload) == ["l", "p", "n", "u"]
        assert payload == {
            "l": verification["label"],
            "p": verification["positive_atoms"],
            "n": verification["negative_atoms"],
            "u": verification["neutral_atoms"],
        }
        assert _assistant(record) == json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        all_atoms = payload["p"] + payload["n"] + payload["u"]
        assert all_atoms
        assert len(all_atoms) == len(set(all_atoms))
        assert all(atom in verification["source"] for atom in all_atoms)
        slots = []
        source = verification["source"]
        subject = verification["subject"]
        subject_start = source.index(subject)
        slots.append((subject_start, subject_start + len(subject), "SUBJECT"))
        for key, marker in (("p", "P"), ("n", "N"), ("u", "U")):
            for atom in payload[key]:
                start = source.index(atom)
                slots.append((start, start + len(atom), marker))
        assert verification["template_signature"] == _signature(source, slots)
        labels[(record["split"], payload["l"])] += 1

    for split, count in (("train", 40), ("dev", 12), ("cal", 12)):
        assert labels[(split, "Positive")] == count
        assert labels[(split, "Negative")] == count
        assert labels[(split, "Neutral")] == count
        assert labels[(split, "Mixed")] == count


def test_calibration_sentiment_uses_implicit_held_out_evidence() -> None:
    records = generate_sentiment_records("cal", 48)
    forbidden_cues = (
        "impressed",
        "disappointed",
        "mixed experience",
        "no opinion",
        "recommend it",
        "return it",
        "positive",
        "negative",
        "neutral",
    )
    evidence_by_split = {}
    for split in ("train", "dev", "cal"):
        atoms = set()
        for record in generate_sentiment_records(split, 48):
            verification = record["verification"]
            atoms.update(verification["positive_atoms"])
            atoms.update(verification["negative_atoms"])
            atoms.update(verification["neutral_atoms"])
        evidence_by_split[split] = atoms
    assert evidence_by_split["cal"].isdisjoint(evidence_by_split["train"])
    assert evidence_by_split["cal"].isdisjoint(evidence_by_split["dev"])

    single_polarity_shapes = set()
    for record in records:
        verification = record["verification"]
        source = verification["source"].casefold()
        assert not any(cue in source for cue in forbidden_cues)
        if verification["label"] != "Mixed":
            # All three non-mixed labels share one surface structure, preventing
            # calibration labels from being inferred from a template cue.
            single_polarity_shapes.add(
                re.sub(r"\{[PNU]\}", "{E}", verification["template_signature"])
            )
    assert single_polarity_shapes == {"For the {SUBJECT}, {E}, and {E}."}


def test_messages_match_production_chat_contract() -> None:
    ner = generate_ner_records("dev", 1)[0]
    sentiment = generate_sentiment_records("dev", 1)[0]
    assert ner["messages"][0]["content"] == (
        "Extract every named entity requested, preserve exact spans, use only the requested "
        "entity types, and add no commentary."
    )
    assert sentiment["messages"][0]["content"].startswith(
        "Classify sentiment. Return JSON only with l as Positive"
    )
    assert ner["messages"][1]["content"].startswith("Extract every named entity and label it ")
    assert sentiment["messages"][1]["content"].startswith(
        "Classify as Positive, Negative, or Neutral and give a one-sentence reason:"
    )


def test_dataset_verifier_rejects_actual_template_leakage() -> None:
    same_family = generate_ner_records("train", 8)[:2]
    leaked = dict(same_family[1])
    leaked["id"] = "ft-cal-ner-deliberate-template-leak"
    leaked["family"] = "renamed_but_structurally_identical"
    leaked["split"] = "cal"
    with pytest.raises(ValueError, match="templates leak between train and cal"):
        verify_records([same_family[0], leaked])

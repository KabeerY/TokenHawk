"""Fail-closed verification for every generated fine-tuning record."""

from __future__ import annotations

import ast
from collections import defaultdict
from copy import deepcopy
import json
from typing import Any, Iterable, Mapping

from app.contracts import extract_answer_contract
from app.validators import ValidationStatus, validate_answer


_CATEGORIES = {
    "named_entity_recognition",
    "sentiment_classification",
    "summary_repair",
    "code_generation",
}
_SPLITS = {"train", "dev", "cal"}
_NER_TYPES = {"PERSON", "ORGANIZATION", "LOCATION", "DATE"}


def _template_signature(
    source: str, slots: list[tuple[int, int, str]]
) -> str:
    cursor = 0
    pieces: list[str] = []
    for start, end, label in sorted(slots):
        if start < cursor or start < 0 or end <= start or end > len(source):
            raise ValueError("template signature slots overlap or are invalid")
        pieces.extend((source[cursor:start], "{" + label + "}"))
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


def _messages(record: Mapping[str, Any]) -> tuple[str, str, str]:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("messages must contain exactly system, user, assistant")
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError("messages roles are not system, user, assistant")
    contents = tuple(message.get("content") for message in messages)
    if any(not isinstance(content, str) or not content.strip() for content in contents):
        raise ValueError("message content must be non-empty text")
    return contents  # type: ignore[return-value]


def _verify_ner(record: Mapping[str, Any], answer: str) -> None:
    verification = record["verification"]
    if verification.get("kind") != "ner_exact_spans":
        raise ValueError("wrong NER verification kind")
    source = verification.get("source")
    entities = verification.get("entities")
    if not isinstance(source, str) or not isinstance(entities, list) or not entities:
        raise ValueError("invalid NER verification payload")
    expected: list[tuple[str, str]] = []
    signature_slots: list[tuple[int, int, str]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("NER entity must be an object")
        text, kind = entity.get("text"), entity.get("type")
        start, end = entity.get("start"), entity.get("end")
        if (
            not isinstance(text, str)
            or kind not in _NER_TYPES
            or not isinstance(start, int)
            or not isinstance(end, int)
            or source[start:end] != text
        ):
            raise ValueError("NER span is not exact")
        key = (text, kind, start, end)
        if key in seen:
            raise ValueError("duplicate NER span")
        seen.add(key)
        expected.append((kind, text))
        signature_slots.append((start, end, kind))
    parsed: list[tuple[str, str]] = []
    for item in answer.split("; "):
        if ": " not in item:
            raise ValueError("NER answer item is malformed")
        kind, text = item.split(": ", 1)
        if kind not in _NER_TYPES or not text:
            raise ValueError("NER answer type or text is invalid")
        parsed.append((kind, text))
    if parsed != expected or len(parsed) != len(set(parsed)):
        raise ValueError("NER answer does not exactly match verified entities")
    if verification.get("template_signature") != _template_signature(source, signature_slots):
        raise ValueError("NER template signature does not match the source structure")


def _verify_sentiment(record: Mapping[str, Any], answer: str) -> None:
    verification = record["verification"]
    if verification.get("kind") != "sentiment_atoms":
        raise ValueError("wrong sentiment verification kind")
    try:
        payload = json.loads(answer)
    except json.JSONDecodeError as exc:
        raise ValueError("sentiment answer is not JSON") from exc
    expected = {
        "l": verification.get("label"),
        "p": verification.get("positive_atoms"),
        "n": verification.get("negative_atoms"),
        "u": verification.get("neutral_atoms"),
    }
    if payload != expected or list(payload) != ["l", "p", "n", "u"]:
        raise ValueError("sentiment answer does not exactly match verified atoms")
    source = verification.get("source")
    atoms = expected["p"] + expected["n"] + expected["u"]
    if not isinstance(source, str) or any(atom not in source for atom in atoms):
        raise ValueError("sentiment atom is not an exact source fragment")
    subject = verification.get("subject")
    if not isinstance(subject, str) or not subject or subject not in source:
        raise ValueError("sentiment subject is not an exact source fragment")
    subject_start = source.index(subject)
    slots = [(subject_start, subject_start + len(subject), "SUBJECT")]
    for field, label in (("p", "P"), ("n", "N"), ("u", "U")):
        for atom in expected[field]:
            start = source.index(atom)
            slots.append((start, start + len(atom), label))
    if verification.get("template_signature") != _template_signature(source, slots):
        raise ValueError("sentiment template signature does not match the source structure")


def _verify_summary(record: Mapping[str, Any], answer: str) -> None:
    verification = record["verification"]
    if verification.get("kind") != "summary_repair":
        raise ValueError("wrong summary verification kind")
    contract_text = verification.get("contract_text")
    failed = verification.get("failed_draft")
    atoms = verification.get("semantic_atoms")
    if not isinstance(contract_text, str) or not isinstance(failed, str) or not isinstance(atoms, list):
        raise ValueError("invalid summary verification payload")
    contract = extract_answer_contract(contract_text)
    if contract.issues:
        raise ValueError("summary contract is not fully understood")
    if validate_answer(failed, contract).status is not ValidationStatus.FAIL:
        raise ValueError("summary failed draft does not actually fail")
    if validate_answer(answer, contract).status is not ValidationStatus.PASS:
        raise ValueError("summary gold does not satisfy its contract")
    structure = verification.get("structure_signature")
    if (
        not isinstance(structure, str)
        or verification.get("template_signature") != f"summary:{structure}"
    ):
        raise ValueError("summary template signature is invalid")
    folded = answer.casefold()
    if any(not isinstance(atom, str) or atom.casefold() not in folded for atom in atoms):
        raise ValueError("summary gold omits a semantic atom")


def _verify_code(record: Mapping[str, Any], answer: str) -> None:
    verification = record["verification"]
    if verification.get("kind") != "python_function":
        raise ValueError("wrong code verification kind")
    function_name = verification.get("function_name")
    tests = verification.get("tests")
    if not isinstance(function_name, str) or not isinstance(tests, list) or not tests:
        raise ValueError("invalid code verification payload")
    tree = ast.parse(answer)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("code gold must contain exactly one function")
    if tree.body[0].name != function_name:
        raise ValueError("code function name does not match verification")
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Lambda)
    if any(isinstance(node, forbidden) for node in ast.walk(tree)):
        raise ValueError("code gold contains a forbidden construct")
    safe_builtins = {
        "dict": dict,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "set": set,
        "sorted": sorted,
        "sum": sum,
        "zip": zip,
    }
    namespace: dict[str, Any] = {"__builtins__": safe_builtins}
    exec(compile(tree, "<verified-finetune-code>", "exec"), namespace, namespace)
    function = namespace[function_name]
    for case in tests:
        if not isinstance(case, dict):
            raise ValueError("code test must be an object")
        actual = function(
            *deepcopy(case.get("args", [])),
            **deepcopy(case.get("kwargs", {})),
        )
        if actual != case.get("expected"):
            raise ValueError("code gold fails a serialized test")


def verify_records(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    materialized = list(records)
    if not materialized:
        raise ValueError("dataset must not be empty")
    identifiers: set[str] = set()
    prompts: set[str] = set()
    families_by_split: dict[str, set[str]] = defaultdict(set)
    templates_by_split: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for record in materialized:
        if set(record) != {"id", "category", "family", "split", "messages", "verification"}:
            raise ValueError("record fields do not match the dataset schema")
        identifier, category = record["id"], record["category"]
        family, split = record["family"], record["split"]
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("record ID is empty or duplicated")
        if category not in _CATEGORIES or split not in _SPLITS:
            raise ValueError("record category or split is invalid")
        if not isinstance(family, str) or not family:
            raise ValueError("record family is invalid")
        identifiers.add(identifier)
        families_by_split[split].add(family)
        _, user, assistant = _messages(record)
        if user in prompts:
            raise ValueError("duplicate user prompt would overweight one example")
        prompts.add(user)
        if not isinstance(record["verification"], dict):
            raise ValueError("verification must be an object")
        template_signature = record["verification"].get("template_signature")
        if not isinstance(template_signature, str) or not template_signature:
            raise ValueError("verification template signature is missing")
        if category == "code_generation":
            prefix = f"code_{split}_"
            if not family.startswith(prefix) or template_signature != (
                "code:" + family.removeprefix(prefix)
            ):
                raise ValueError("code template signature is invalid")
        templates_by_split[split].add(template_signature)

        if category == "named_entity_recognition":
            _verify_ner(record, assistant)
        elif category == "sentiment_classification":
            _verify_sentiment(record, assistant)
        elif category == "summary_repair":
            _verify_summary(record, assistant)
        else:
            _verify_code(record, assistant)
        counts[split][category] += 1

    for left, right in (("train", "dev"), ("train", "cal"), ("dev", "cal")):
        overlap = families_by_split[left] & families_by_split[right]
        if overlap:
            raise ValueError(f"families leak between {left} and {right}: {sorted(overlap)}")
        template_overlap = templates_by_split[left] & templates_by_split[right]
        if template_overlap:
            raise ValueError(
                f"templates leak between {left} and {right}: {sorted(template_overlap)}"
            )

    return {
        "record_count": len(materialized),
        "prompt_count": len(prompts),
        "counts": {split: dict(sorted(values.items())) for split, values in sorted(counts.items())},
        "families": {split: sorted(values) for split, values in sorted(families_by_split.items())},
        "templates": {split: sorted(values) for split, values in sorted(templates_by_split.items())},
    }


__all__ = ["verify_records"]

"""Serializable schemas for tasks, rubrics, and mechanically checked tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class TaskCategory(str, Enum):
    FACTUAL = "factual_knowledge"
    MATH = "mathematical_reasoning"
    SENTIMENT = "sentiment_classification"
    SUMMARY = "text_summarization"
    NER = "named_entity_recognition"
    DEBUG = "code_debugging"
    LOGIC = "logical_reasoning"
    CODE = "code_generation"


class DatasetSplit(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    CAL = "cal"
    STRESS = "stress"
    BLIND = "blind"
    RETIRED = "retired"


def _nonempty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class ConceptRequirement:
    """A semantic atom, accepted when any listed surface form is present.

    This is intentionally a coverage heuristic, not a semantic judge.
    """

    name: str
    alternatives: tuple[str, ...]

    def __post_init__(self) -> None:
        _nonempty(self.name, "concept name")
        if not self.alternatives or any(not item.strip() for item in self.alternatives):
            raise ValueError("concept alternatives must contain non-empty strings")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConceptRequirement":
        return cls(str(data["name"]), tuple(str(x) for x in data["alternatives"]))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "alternatives": list(self.alternatives)}


@dataclass(frozen=True)
class NumberRequirement:
    """A numeric result that must occur in an answer within a tolerance."""

    value: str
    label: str = "result"
    tolerance: str = "0"

    def __post_init__(self) -> None:
        _nonempty(self.value, "number value")
        _nonempty(self.label, "number label")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NumberRequirement":
        return cls(
            value=str(data["value"]),
            label=str(data.get("label", "result")),
            tolerance=str(data.get("tolerance", "0")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "label": self.label, "tolerance": self.tolerance}


@dataclass(frozen=True)
class EntityRequirement:
    text: str
    entity_type: str

    def __post_init__(self) -> None:
        _nonempty(self.text, "entity text")
        _nonempty(self.entity_type, "entity type")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityRequirement":
        return cls(str(data["text"]), str(data["entity_type"]))

    def to_dict(self) -> dict[str, str]:
        return {"text": self.text, "entity_type": self.entity_type}


@dataclass(frozen=True)
class FormatRequirement:
    sentence_count: int | None = None
    bullet_count: int | None = None
    numbered_item_count: int | None = None
    max_words_per_bullet: int | None = None
    max_words_per_numbered_item: int | None = None
    max_total_words: int | None = None
    exact_total_words: int | None = None

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_total_words is not None and self.exact_total_words is not None:
            raise ValueError("max_total_words and exact_total_words are mutually exclusive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FormatRequirement | None":
        if data is None:
            return None
        fields = {
            name: (None if data.get(name) is None else int(data[name]))
            for name in (
                "sentence_count",
                "bullet_count",
                "numbered_item_count",
                "max_words_per_bullet",
                "max_words_per_numbered_item",
                "max_total_words",
                "exact_total_words",
            )
        }
        return cls(**fields)

    def to_dict(self) -> dict[str, int | None]:
        return {
            "sentence_count": self.sentence_count,
            "bullet_count": self.bullet_count,
            "numbered_item_count": self.numbered_item_count,
            "max_words_per_bullet": self.max_words_per_bullet,
            "max_words_per_numbered_item": self.max_words_per_numbered_item,
            "max_total_words": self.max_total_words,
            "exact_total_words": self.exact_total_words,
        }


@dataclass(frozen=True)
class CodeTest:
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    expected: Any = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CodeTest":
        return cls(tuple(data.get("args", ())), dict(data.get("kwargs", {})), data.get("expected"))

    def to_dict(self) -> dict[str, Any]:
        return {"args": list(self.args), "kwargs": dict(self.kwargs), "expected": self.expected}


@dataclass(frozen=True)
class CodeRequirement:
    function_name: str
    tests: tuple[CodeTest, ...]
    timeout_seconds: float = 1.0

    def __post_init__(self) -> None:
        _nonempty(self.function_name, "function_name")
        if not self.function_name.isidentifier():
            raise ValueError("function_name must be a Python identifier")
        if not self.tests:
            raise ValueError("code requirement must contain at least one test")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CodeRequirement | None":
        if data is None:
            return None
        return cls(
            function_name=str(data["function_name"]),
            tests=tuple(CodeTest.from_dict(x) for x in data["tests"]),
            timeout_seconds=float(data.get("timeout_seconds", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "tests": [test.to_dict() for test in self.tests],
            "timeout_seconds": self.timeout_seconds,
        }


@dataclass(frozen=True)
class Rubric:
    concepts: tuple[ConceptRequirement, ...] = ()
    numbers: tuple[NumberRequirement, ...] = ()
    accepted_labels: tuple[str, ...] = ()
    positive_evidence: tuple[ConceptRequirement, ...] = ()
    negative_evidence: tuple[ConceptRequirement, ...] = ()
    entities: tuple[EntityRequirement, ...] = ()
    assignments: tuple[tuple[str, str], ...] = ()
    ordered_items: tuple[str, ...] = ()
    format: FormatRequirement | None = None
    code: CodeRequirement | None = None

    def __post_init__(self) -> None:
        if not any(
            (
                self.concepts,
                self.numbers,
                self.accepted_labels,
                self.positive_evidence,
                self.negative_evidence,
                self.entities,
                self.assignments,
                self.ordered_items,
                self.format,
                self.code,
            )
        ):
            raise ValueError("rubric must contain at least one check")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Rubric":
        return cls(
            concepts=tuple(ConceptRequirement.from_dict(x) for x in data.get("concepts", ())),
            numbers=tuple(NumberRequirement.from_dict(x) for x in data.get("numbers", ())),
            accepted_labels=tuple(str(x) for x in data.get("accepted_labels", ())),
            positive_evidence=tuple(
                ConceptRequirement.from_dict(x) for x in data.get("positive_evidence", ())
            ),
            negative_evidence=tuple(
                ConceptRequirement.from_dict(x) for x in data.get("negative_evidence", ())
            ),
            entities=tuple(EntityRequirement.from_dict(x) for x in data.get("entities", ())),
            assignments=tuple((str(x[0]), str(x[1])) for x in data.get("assignments", ())),
            ordered_items=tuple(str(x) for x in data.get("ordered_items", ())),
            format=FormatRequirement.from_dict(data.get("format")),
            code=CodeRequirement.from_dict(data.get("code")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "concepts": [x.to_dict() for x in self.concepts],
            "numbers": [x.to_dict() for x in self.numbers],
            "accepted_labels": list(self.accepted_labels),
            "positive_evidence": [x.to_dict() for x in self.positive_evidence],
            "negative_evidence": [x.to_dict() for x in self.negative_evidence],
            "entities": [x.to_dict() for x in self.entities],
            "assignments": [list(x) for x in self.assignments],
            "ordered_items": list(self.ordered_items),
            "format": None if self.format is None else self.format.to_dict(),
            "code": None if self.code is None else self.code.to_dict(),
        }


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    prompt: str
    category: TaskCategory
    split: DatasetSplit
    family_id: str
    rubric: Rubric
    gold_answer: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.task_id, "task_id")
        _nonempty(self.prompt, "prompt")
        _nonempty(self.family_id, "family_id")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalTask":
        return cls(
            task_id=str(data["task_id"]),
            prompt=str(data["prompt"]),
            category=TaskCategory(data["category"]),
            split=DatasetSplit(data["split"]),
            family_id=str(data["family_id"]),
            rubric=Rubric.from_dict(data["rubric"]),
            gold_answer=(None if data.get("gold_answer") is None else str(data["gold_answer"])),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "category": self.category.value,
            "split": self.split.value,
            "family_id": self.family_id,
            "rubric": self.rubric.to_dict(),
            "gold_answer": self.gold_answer,
            "metadata": dict(self.metadata),
        }

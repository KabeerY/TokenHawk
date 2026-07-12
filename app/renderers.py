"""Small deterministic renderers for typed, lossless answer payloads.

Renderers add fixed connective text only.  They never infer a sentiment label,
entity type, numeric unit, or logic assignment.  Unsafe/ambiguous payloads are
rejected so the caller can fall back to direct model text rather than emit a
silently damaged answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import math
import re
from typing import TypeAlias


def _single_line(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{field} must not have surrounding whitespace")
    if any(character in value for character in "\r\n\x00"):
        raise ValueError(f"{field} must be a single safe line")
    return value


def _sentence_fragment(value: str, field: str) -> str:
    fragment = _single_line(value, field)
    fragment = fragment.rstrip(".!?").rstrip()
    if not fragment:
        raise ValueError(f"{field} must contain text before punctuation")
    if re.search(r"[.!?]", fragment):
        raise ValueError(f"{field} contains sentence-ending punctuation")
    return fragment


def _join_evidence(values: Sequence[str], field: str) -> str:
    cleaned = [_sentence_fragment(value, f"{field}[{index}]") for index, value in enumerate(values)]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


@dataclass(frozen=True, slots=True)
class SentimentEvidence:
    label: str
    positive: tuple[str, ...] = ()
    negative: tuple[str, ...] = ()
    neutral: tuple[str, ...] = ()


def render_sentiment(
    label: str | SentimentEvidence,
    *,
    positive: Sequence[str] = (),
    negative: Sequence[str] = (),
    neutral: Sequence[str] = (),
) -> str:
    """Render an explicit label and evidence as exactly one sentence."""

    if isinstance(label, SentimentEvidence):
        if positive or negative or neutral:
            raise ValueError("do not combine a SentimentEvidence payload with keyword evidence")
        payload = label
    else:
        payload = SentimentEvidence(
            label=label,
            positive=tuple(positive),
            negative=tuple(negative),
            neutral=tuple(neutral),
        )

    clean_label = _single_line(payload.label, "label")
    if not re.fullmatch(r"[A-Za-z][A-Za-z -]{0,30}", clean_label):
        raise ValueError("label must be a short textual classification")
    parts: list[str] = []
    positive_text = _join_evidence(payload.positive, "positive")
    negative_text = _join_evidence(payload.negative, "negative")
    neutral_text = _join_evidence(payload.neutral, "neutral")
    if positive_text:
        parts.append(f"positive evidence: {positive_text}")
    if negative_text:
        parts.append(f"negative evidence: {negative_text}")
    if neutral_text:
        parts.append(f"neutral evidence: {neutral_text}")
    if not parts:
        raise ValueError("at least one evidence fragment is required")
    return f"{clean_label} — {'; '.join(parts)}."


_NER_TYPES = frozenset(("PERSON", "ORGANIZATION", "LOCATION", "DATE"))


@dataclass(frozen=True, slots=True)
class TypedEntity:
    text: str
    entity_type: str


def render_ner(entities: Sequence[TypedEntity | tuple[str, str]]) -> str:
    """Render exact entity spans without rewriting or normalizing their text."""

    if not entities:
        raise ValueError("at least one typed entity is required")
    rendered: list[str] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(entities):
        entity = raw if isinstance(raw, TypedEntity) else TypedEntity(*raw)
        text = _single_line(entity.text, f"entities[{index}].text")
        entity_type = _single_line(entity.entity_type, f"entities[{index}].entity_type").upper()
        if entity_type not in _NER_TYPES:
            raise ValueError(f"unsupported NER type: {entity.entity_type}")
        key = (text, entity_type)
        if key in seen:
            raise ValueError(f"duplicate typed entity at index {index}")
        seen.add(key)
        rendered.append(f"{text} ({entity_type})")
    return "; ".join(rendered)


Numeric: TypeAlias = int | float | Decimal | str
_NUMERIC_RE = re.compile(r"[-+]?(?:\d[\d,]*)(?:\.\d+)?(?:/\d+)?")


def _numeric_text(value: Numeric) -> str:
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric result")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("numeric result must be finite")
    text = str(value)
    if not _NUMERIC_RE.fullmatch(text):
        raise ValueError("numeric result must be a plain integer, decimal, or fraction")
    return text


def render_numeric_result(
    result: Numeric,
    *,
    calculation: str | None = None,
    units: str | None = None,
    label: str | None = None,
) -> str:
    """Render a numeric result and optional calculation as one sentence.

    ``calculation`` is an expression without its final equality; the renderer
    appends the declared result.  It is not evaluated here, so a solver must
    verify the arithmetic before constructing this payload.
    """

    result_text = _numeric_text(result)
    units_text = ""
    if units is not None:
        units_text = " " + _sentence_fragment(units, "units")
    prefix = ""
    if label is not None:
        prefix = _sentence_fragment(label, "label") + ": "
    visible_result = result_text + units_text
    if calculation is None:
        return f"{prefix}{visible_result}."
    expression = _single_line(calculation, "calculation")
    if not re.fullmatch(r"[A-Za-z0-9_ ,.$€£+\-*/%()^]+", expression):
        raise ValueError("calculation contains unsupported non-mathematical characters")
    if "=" in expression:
        raise ValueError("calculation must omit the final equality")
    return f"{prefix}{visible_result} ({expression} = {visible_result})."


AssignmentInput: TypeAlias = Mapping[str, str] | Sequence[tuple[str, str]]


def _assignment_atom(value: str, field: str) -> str:
    atom = _single_line(value, field)
    if any(character in atom for character in ";="):
        raise ValueError(f"{field} contains a reserved assignment delimiter")
    return atom


def render_logic_assignments(assignments: AssignmentInput) -> str:
    """Render explicit assignments in caller-provided deterministic order."""

    items = list(assignments.items()) if isinstance(assignments, Mapping) else list(assignments)
    if not items:
        raise ValueError("at least one logic assignment is required")
    rendered: list[str] = []
    seen_keys: set[str] = set()
    for index, pair in enumerate(items):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"assignments[{index}] must be a key/value pair")
        raw_key, raw_value = pair
        key = _assignment_atom(raw_key, f"assignments[{index}].key")
        value = _assignment_atom(raw_value, f"assignments[{index}].value")
        normalized_key = key.casefold()
        if normalized_key in seen_keys:
            raise ValueError(f"duplicate assignment key: {key}")
        seen_keys.add(normalized_key)
        rendered.append(f"{key}={value}")
    return "; ".join(rendered) + "."


__all__ = [
    "SentimentEvidence",
    "TypedEntity",
    "render_logic_assignments",
    "render_ner",
    "render_numeric_result",
    "render_sentiment",
]

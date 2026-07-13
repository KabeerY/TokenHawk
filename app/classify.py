"""Conservative zero-token task categorization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class Category(str, Enum):
    FACTUAL = "factual_knowledge"
    MATH = "mathematical_reasoning"
    SENTIMENT = "sentiment_classification"
    SUMMARY = "text_summarization"
    NER = "named_entity_recognition"
    DEBUG = "code_debugging"
    LOGIC = "logical_reasoning"
    CODE = "code_generation"


@dataclass(frozen=True, slots=True)
class Classification:
    category: Category
    confidence: str
    signals: tuple[str, ...]


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE) is not None


def classify_prompt(prompt: str) -> Classification:
    """Classify explicit task intent; factual is the conservative fallback."""

    text = prompt.strip()
    if _has(r"named entit|\bPERSON\b.*\b(?:ORG|ORGANIZATION)\b|extract .*\bentities\b", text):
        return Classification(Category.NER, "high", ("entity_schema",))
    if _has(r"classif(?:y|ication).*sentiment|\bPositive\b.*\bNegative\b.*\bNeutral\b|sentiment of", text):
        return Classification(Category.SENTIMENT, "high", ("sentiment_labels",))
    if _has(
        r"\bsummari[sz]e\b|\bsummary\b.*(?:sentence|bullet|word)|condense|"
        r"\bextract\b.*\b(?:numbered\s+)?(?:actions?|steps?|points?|items?)\b",
        text,
    ):
        return Classification(Category.SUMMARY, "high", ("summary_instruction",))

    has_code_block = "```" in text or _has(r"\bdef\s+\w+\s*\(", text)
    if _has(r"\b(?:fix|debug|bug|incorrect|correct(?:ed|ing)?|should .* but|find and fix)\b", text) and (
        has_code_block or _has(r"\bfunction\b|\bcode\b|\bimplementation\b", text)
    ):
        return Classification(Category.DEBUG, "high", ("repair_intent", "code"))
    if _has(r"\b(?:write|implement|create)\b.*\b(?:python\s+)?(?:function|method|class|code)\b", text):
        return Classification(Category.CODE, "high", ("generation_intent", "code"))

    if _has(
        r"\beach\b.*\bdifferent\b|\bconstraint|\bexactly one\b|"
        r"\bwho (?:owns|has|is)|\bdetermine every\b|"
        r"\b(?:distinct|different) positions?\b|\bcomplete (?:the )?order\b",
        text,
    ):
        return Classification(Category.LOGIC, "medium", ("constraint_language",))

    numeric = len(re.findall(r"(?<!\w)\d+(?:[.,]\d+)?%?", text)) >= 2
    asks_quantity = _has(
        r"\bhow (?:many|much|far|long)|\bcalculate\b|\btotal cost\b|"
        r"\bfinal price\b|\bremain(?:s|ing)?\b|"
        r"\bwhat is (?:the )?(?:final|total|remaining|new|value|number|amount|"
        r"balance|population|probability|distance|cost|charge|price)\b|"
        r"\bwhat (?:does|do|would)\b[^?]{0,80}\bcost\b",
        text,
    )
    arithmetic_language = _has(r"\bpercent|\bpercentage|\brestock|\bdiscount|\btax|\bper\b.*\b(?:hour|item|cup|unit)", text)
    if (numeric and asks_quantity) or (numeric and arithmetic_language):
        return Classification(Category.MATH, "medium", ("numeric", "quantity_request"))

    return Classification(Category.FACTUAL, "low", ("fallback",))

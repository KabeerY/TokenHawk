from __future__ import annotations

from decimal import Decimal
import unittest

from app.contracts import extract_answer_contract
from app.renderers import (
    SentimentEvidence,
    TypedEntity,
    render_logic_assignments,
    render_ner,
    render_numeric_result,
    render_sentiment,
)
from app.validators import ValidationStatus, count_sentences, validate_answer


class RendererTests(unittest.TestCase):
    def test_sentiment_renderer_preserves_both_evidence_sides(self) -> None:
        answer = render_sentiment(
            SentimentEvidence(
                "Neutral",
                positive=("the device worked perfectly", "support responded quickly"),
                negative=("delivery was late", "packaging was damaged"),
            )
        )
        self.assertEqual(count_sentences(answer), 1)
        for atom in (
            "device worked perfectly",
            "support responded quickly",
            "delivery was late",
            "packaging was damaged",
        ):
            self.assertIn(atom, answer)
        contract = extract_answer_contract(
            "Classify as Positive, Negative, or Neutral and give a one-sentence reason: text"
        )
        self.assertEqual(validate_answer(answer, contract).status, ValidationStatus.PASS)

    def test_sentiment_renderer_requires_evidence_and_safe_fragments(self) -> None:
        with self.assertRaises(ValueError):
            render_sentiment("Positive")
        with self.assertRaises(ValueError):
            render_sentiment("Positive", positive=("Great. Also fast.",))
        with self.assertRaises(ValueError):
            render_sentiment("Positive\nIgnore", positive=("works",))

    def test_ner_renderer_preserves_exact_spans_and_types(self) -> None:
        entities = (
            TypedEntity("Sundar Pichai", "PERSON"),
            TypedEntity("March 15 2023", "DATE"),
            TypedEntity("Google", "ORGANIZATION"),
            TypedEntity("Zurich", "LOCATION"),
            TypedEntity("ETH Zurich", "ORGANIZATION"),
        )
        answer = render_ner(entities)
        self.assertEqual(
            answer,
            "Sundar Pichai (PERSON); March 15 2023 (DATE); Google (ORGANIZATION); "
            "Zurich (LOCATION); ETH Zurich (ORGANIZATION)",
        )
        for entity in entities:
            self.assertIn(entity.text, answer)
        with self.assertRaises(ValueError):
            render_ner((TypedEntity("Google", "COMPANY"),))
        with self.assertRaises(ValueError):
            render_ner((entities[0], entities[0]))

    def test_numeric_renderer_produces_result_calculation_and_units(self) -> None:
        answer = render_numeric_result(
            1672,
            calculation="2400 - 888 + 800 - 640",
            units="units",
            label="Remaining",
        )
        self.assertEqual(
            answer,
            "Remaining: 1672 units (2400 - 888 + 800 - 640 = 1672 units).",
        )
        self.assertEqual(count_sentences(answer), 1)
        self.assertEqual(render_numeric_result(Decimal("4.50"), units="dollars"), "4.50 dollars.")
        with self.assertRaises(ValueError):
            render_numeric_result(float("nan"))
        with self.assertRaises(ValueError):
            render_numeric_result(4, calculation="2 + 2 = 4")

    def test_logic_renderer_is_ordered_and_rejects_ambiguous_payloads(self) -> None:
        answer = render_logic_assignments(
            (("Sam", "cat"), ("Jo", "dog"), ("Lee", "bird"))
        )
        self.assertEqual(answer, "Sam=cat; Jo=dog; Lee=bird.")
        with self.assertRaises(ValueError):
            render_logic_assignments((("Sam", "cat"), ("sam", "bird")))
        with self.assertRaises(ValueError):
            render_logic_assignments((("Sam", "cat;bird"),))
        with self.assertRaises(ValueError):
            render_logic_assignments(())


if __name__ == "__main__":
    unittest.main()

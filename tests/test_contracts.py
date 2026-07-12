from __future__ import annotations

import unittest

from app.contracts import (
    AnswerContract,
    ContractIssue,
    ContractIssueKind,
    WordLimit,
    extract_answer_contract,
)
from app.validators import ValidationStatus, count_sentences, validate_answer


class ContractExtractionTests(unittest.TestCase):
    def test_extracts_retired_summary_bullet_contract(self) -> None:
        contract = extract_answer_contract(
            "Summarize the passage in exactly three bullet points, "
            "each no longer than 15 words: text"
        )
        self.assertEqual(contract.bullet_count, 3)
        self.assertEqual(
            contract.word_limits,
            (WordLimit("maximum", 15, "bullet", "each no longer than 15 words"),),
        )
        self.assertTrue(contract.is_fully_understood)

    def test_extracts_numbered_items_and_strict_under_limit(self) -> None:
        contract = extract_answer_contract(
            "Extract as exactly four numbered items, each under 6 words: text"
        )
        self.assertEqual(contract.numbered_item_count, 4)
        self.assertEqual(contract.word_limits[0].kind, "maximum")
        self.assertEqual(contract.word_limits[0].count, 5)
        self.assertEqual(contract.word_limits[0].scope, "numbered_item")

        points = extract_answer_contract(
            "Summarize in exactly two numbered points, each no longer than 18 words: text"
        )
        self.assertEqual(points.numbered_item_count, 2)
        self.assertEqual(points.word_limits[0].scope, "numbered_item")

    def test_extracts_sentiment_labels_and_scoped_justification(self) -> None:
        contract = extract_answer_contract(
            "Classify the sentiment as Positive, Negative, or Neutral and give "
            "a one-sentence reason: 'It works.'"
        )
        self.assertEqual(contract.allowed_labels, ("Positive", "Negative", "Neutral"))
        self.assertEqual(contract.justification_sentence_count, 1)
        self.assertIsNone(contract.sentence_count)
        self.assertFalse(contract.issues)

    def test_extracts_ner_types_in_requested_order(self) -> None:
        contract = extract_answer_contract(
            "Extract every named entity and label it PERSON, ORGANIZATION, LOCATION, or DATE."
        )
        self.assertEqual(
            contract.ner_types,
            ("PERSON", "ORGANIZATION", "LOCATION", "DATE"),
        )

    def test_extracts_python_function_names_from_signature_and_source(self) -> None:
        signature = extract_answer_contract(
            "Write Python function second_largest(nums) returning a number."
        )
        source = extract_answer_contract(
            "This function is broken: def get_max(nums): return nums[0]. Fix it."
        )
        self.assertEqual(signature.python_function_name, "second_largest")
        self.assertEqual(source.python_function_name, "get_max")

    def test_unnamed_function_is_unknown_not_invented(self) -> None:
        contract = extract_answer_contract(
            "Write a Python function that returns the second-largest number."
        )
        self.assertIsNone(contract.python_function_name)
        self.assertTrue(
            any(
                issue.kind is ContractIssueKind.UNKNOWN
                and issue.field == "python_function_name"
                for issue in contract.issues
            )
        )

    def test_conflicting_counts_are_surfaced_and_not_chosen(self) -> None:
        contract = extract_answer_contract(
            "Summarize in exactly two sentences and exactly three sentences."
        )
        self.assertIsNone(contract.sentence_count)
        self.assertTrue(contract.has_conflicts)
        self.assertIn("[2, 3]", contract.issues[0].detail)

    def test_exact_word_count_over_maximum_is_conflict(self) -> None:
        contract = extract_answer_contract(
            "Answer in exactly 20 words and no more than 10 words."
        )
        self.assertEqual(len(contract.word_limits), 2)
        self.assertTrue(contract.has_conflicts)

    def test_vague_and_unsupported_formats_are_visible(self) -> None:
        contract = extract_answer_contract(
            "Briefly return a concise answer as JSON in a few sentences."
        )
        fields = {issue.field for issue in contract.issues}
        self.assertTrue({"vague_length", "vague_count", "unsupported_format"} <= fields)


class DeterministicValidationTests(unittest.TestCase):
    def test_validates_exact_bullet_only_output_and_per_item_words(self) -> None:
        contract = extract_answer_contract(
            "Summarize in exactly three bullet points, each at most 4 words: text"
        )
        answer = "- Flexible work saves time.\n- Collaboration remains difficult.\n- Offices become social hubs."
        report = validate_answer(answer, contract)
        self.assertEqual(report.status, ValidationStatus.PASS)
        self.assertTrue(report.fully_validated)

        with_intro = validate_answer("Summary:\n" + answer, contract)
        self.assertEqual(with_intro.status, ValidationStatus.FAIL)
        self.assertIn("bullets:exclusive", {failure.name for failure in with_intro.failures})

    def test_rejects_excess_word_count(self) -> None:
        contract = extract_answer_contract(
            "Give exactly two bullet points, each no longer than 3 words."
        )
        report = validate_answer("- One two three four.\n- Short enough.", contract)
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertTrue(any(check.name.startswith("words:bullet") for check in report.failures))

    def test_validates_label_and_reason_separately(self) -> None:
        contract = extract_answer_contract(
            "Classify as Positive, Negative, or Neutral and give a one-sentence reason: text"
        )
        good = validate_answer(
            "Neutral — delivery was late, but support resolved the problem.", contract
        )
        bad_label = validate_answer(
            "Mixed — delivery was late, but support resolved the problem.", contract
        )
        bad_reason = validate_answer(
            "Neutral — Delivery was late. Support resolved the problem.", contract
        )
        self.assertEqual(good.status, ValidationStatus.PASS)
        self.assertEqual(bad_label.status, ValidationStatus.FAIL)
        self.assertEqual(bad_reason.status, ValidationStatus.FAIL)

    def test_contract_issue_prevents_false_certification(self) -> None:
        issue = ContractIssue(
            ContractIssueKind.UNKNOWN, "vague_length", "briefness is undefined"
        )
        contract = AnswerContract(sentence_count=1, issues=(issue,))
        report = validate_answer("A valid surface sentence.", contract)
        self.assertTrue(report.known_constraints_passed)
        self.assertEqual(report.status, ValidationStatus.INDETERMINATE)

    def test_ner_type_check_is_surface_only(self) -> None:
        contract = extract_answer_contract(
            "Extract every named entity and label it PERSON, ORGANIZATION, LOCATION, or DATE."
        )
        complete = "A (PERSON); B (ORGANIZATION); C (LOCATION); D (DATE)"
        missing = "A (PERSON); B (ORGANIZATION); C (LOCATION)"
        self.assertEqual(validate_answer(complete, contract).status, ValidationStatus.PASS)
        result = validate_answer(missing, contract)
        self.assertEqual(result.status, ValidationStatus.FAIL)
        self.assertIn("label presence only", result.checks[-1].detail)

    def test_python_function_name_uses_ast_not_substring(self) -> None:
        contract = extract_answer_contract("Write Python function clamp(value, low, high).")
        good = validate_answer(
            "```python\ndef clamp(value, low, high):\n    return value\n```", contract
        )
        comment_only = validate_answer("# def clamp(value, low, high):\npass", contract)
        wrong = validate_answer("def clamp_value(value, low, high):\n    return value", contract)
        self.assertEqual(good.status, ValidationStatus.PASS)
        self.assertEqual(comment_only.status, ValidationStatus.FAIL)
        self.assertEqual(wrong.status, ValidationStatus.FAIL)

    def test_sentence_counter_ignores_decimal_points(self) -> None:
        self.assertEqual(count_sentences("The result is 1.875 cups. It costs $4.50."), 2)

    def test_empty_answer_always_fails(self) -> None:
        report = validate_answer("   ", AnswerContract())
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertFalse(report.known_constraints_passed)


if __name__ == "__main__":
    unittest.main()

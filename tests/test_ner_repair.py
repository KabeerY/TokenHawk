from __future__ import annotations

import unittest

from app.io import Result, Task
from app.ner_repair import repair_remote_ner_answer, repair_remote_ner_results


def ner_task(task_id: str, text: str) -> Task:
    return Task(
        task_id,
        "Extract every named entity and label it PERSON, ORGANIZATION, "
        f"LOCATION, or DATE:\n\n'{text}'",
    )


class RemoteNerRepairTests(unittest.TestCase):
    def test_appends_one_omitted_named_forum_without_rewriting_answer(self) -> None:
        task = ner_task(
            "n",
            "Priya Nair represented OceanWatch at the Nairobi Climate Forum "
            "in Nairobi on July 6, 2025.",
        )
        original = "PERSON: Priya Nair; ORGANIZATION: OceanWatch; LOCATION: Nairobi"
        repaired = repair_remote_ner_answer(task, Result("n", original))
        self.assertEqual(
            repaired.answer,
            original + "; ORGANIZATION: Nairobi Climate Forum",
        )

    def test_preserves_existing_phrase_and_avoids_casefolded_duplicate(self) -> None:
        task = ner_task("n", "The Global AI Summit opened in Delhi.")
        for answer in (
            "ORGANIZATION: Global AI Summit; LOCATION: Delhi",
            "global ai summit (ORGANIZATION); Delhi (LOCATION)",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    repair_remote_ner_answer(task, Result("n", answer)),
                    Result("n", answer),
                )

    def test_trims_sentence_leading_non_name_words(self) -> None:
        task = ner_task("n", "At North Sea Energy Conference, Lina spoke.")
        repaired = repair_remote_ner_answer(task, Result("n", "PERSON: Lina"))
        self.assertEqual(
            repaired.answer,
            "PERSON: Lina; ORGANIZATION: North Sea Energy Conference",
        )

    def test_fails_closed_for_multiple_distinct_named_events(self) -> None:
        task = ner_task(
            "n",
            "Asha attended the Nairobi Climate Forum and Global AI Summit.",
        )
        answer = Result("n", "PERSON: Asha")
        self.assertEqual(repair_remote_ner_answer(task, answer), answer)

    def test_ignores_bare_or_lowercase_generic_event_words(self) -> None:
        for text in (
            "Mina spoke at the forum in Accra.",
            "Mina attended Forum in Accra.",
            "Summit United hired Mina in Accra.",
        ):
            with self.subTest(text=text):
                task = ner_task("n", text)
                answer = Result("n", "PERSON: Mina; LOCATION: Accra")
                self.assertEqual(repair_remote_ner_answer(task, answer), answer)

    def test_does_not_modify_non_ner_or_mismatched_results(self) -> None:
        non_ner = Task("f", "What is the Nairobi Climate Forum?")
        answer = Result("f", "It is a forum.")
        self.assertEqual(repair_remote_ner_answer(non_ner, answer), answer)

        task = ner_task("n", "Global AI Summit opened in Delhi.")
        mismatched = Result("other", "LOCATION: Delhi")
        self.assertEqual(repair_remote_ner_answer(task, mismatched), mismatched)

    def test_batch_repair_preserves_order_and_unknown_results(self) -> None:
        tasks = (
            ner_task("n", "Global AI Summit opened in Delhi."),
            Task("f", "What is RAM?"),
        )
        results = (
            Result("n", "LOCATION: Delhi"),
            Result("f", "RAM is volatile memory."),
            Result("extra", "untouched"),
        )
        repaired = repair_remote_ner_results(tasks, results)
        self.assertEqual(
            repaired,
            (
                Result("n", "LOCATION: Delhi; ORGANIZATION: Global AI Summit"),
                results[1],
                results[2],
            ),
        )


if __name__ == "__main__":
    unittest.main()

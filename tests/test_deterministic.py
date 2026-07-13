from __future__ import annotations

import unittest

from app.classify import Category
from app.deterministic import DeterministicAttempt, solve_deterministic, try_deterministic


class DeterministicMathTests(unittest.TestCase):
    def certified(self, prompt: str) -> DeterministicAttempt:
        attempt = solve_deterministic(prompt)
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertTrue(attempt.certified)
        self.assertEqual(attempt.category, Category.MATH)
        self.assertTrue(attempt.evidence)
        self.assertTrue(attempt.reason)
        return attempt

    def test_inventory_sequence_with_quarter_markers(self) -> None:
        attempt = self.certified(
            "A warehouse starts with 2,400 units. In Q1 it sells 37% of stock. "
            "In Q2 it restocks 800 units. In Q3 it sells 640 units. "
            "How many units remain at the end of Q3?"
        )
        self.assertIn("1672", attempt.answer)
        self.assertIn("37%", attempt.answer)

    def test_inventory_sequence_with_continuation_and_implicit_verb(self) -> None:
        generated = self.certified(
            "A depot has 2400 units. It sells 37% of them, receives 800 more, "
            "then ships 640. How many units remain?"
        )
        practice = self.certified(
            "A store has 240 items. It sells 15% on Monday and 60 more on Tuesday. "
            "How many items remain?"
        )
        self.assertIn("1672", generated.answer)
        self.assertIn("144", practice.answer)

    def test_discount_then_tax_uses_discounted_base_and_cents(self) -> None:
        attempt = self.certified(
            "An item costs $200.00. A 15% discount is applied, then 8% sales tax "
            "is charged on the discounted price. What is the final price?"
        )
        self.assertIn("$183.60", attempt.answer)

    def test_monthly_charge_discount_then_tax_shows_subtotal(self) -> None:
        attempt = self.certified(
            "A software plan costs $18.00 per month. A customer receives a 25% "
            "discount, then pays 8% sales tax on the discounted price. What is "
            "the final monthly charge? Show the calculation briefly."
        )
        self.assertIn("$13.50", attempt.answer)
        self.assertIn("$14.58", attempt.answer)

    def test_overlapping_tank_rates_use_only_the_final_leak_interval(self) -> None:
        attempt = self.certified(
            "A tank initially contains 120 litres. A pump adds 18 litres per "
            "minute for 35 minutes. During the final 20 minutes, a leak "
            "simultaneously drains 4 litres per minute. How many litres are in "
            "the tank at the end?"
        )
        self.assertIn("630 litres", attempt.answer)
        self.assertIn("80 litres", attempt.answer)
        self.assertIn("670 litres", attempt.answer)

    def test_remaining_area_is_split_between_exactly_two_categories(self) -> None:
        attempt = self.certified(
            "A 640-square-metre community garden uses 35% of its area for "
            "vegetables. The remaining area is divided equally between flowers "
            "and paths. How many square metres are used for flowers?"
        )
        self.assertIn("416 square metres", attempt.answer)
        self.assertIn("208 square metres", attempt.answer)

    def test_general_organizer_math_grammars_are_solved_exactly(self) -> None:
        cases = (
            (
                "A recipe needs 3/4 cup sugar for 12 cookies. How many cups for "
                "30 cookies, and at $2.40 per cup what is the cost?",
                ("1.875 cups", "$4.50"),
            ),
            (
                "An account has $1,000 and grows by 5% annually for 2 years. "
                "What is the balance?",
                ("$1102.50",),
            ),
            (
                "A town has 20,000 residents and grows by 4% one year and 3% "
                "the next. What is the final population?",
                ("21424 residents",),
            ),
            (
                "A cyclist travels 18 km per hour for 2.5 hours, then 12 km per "
                "hour for 1.5 hours. What is the total distance?",
                ("45 km", "18 km", "63 km"),
            ),
            (
                "A bag has 5 red and 3 blue balls. Two are drawn without "
                "replacement. What is the probability both are red?",
                ("5/14",),
            ),
            (
                "A service charges $10 for the first 5 units and $3 for each "
                "additional unit. What does 12 units cost?",
                ("$31.00",),
            ),
            (
                "After adding 7 to a number and tripling the result, the answer "
                "is 45. What is the number?",
                ("number is 8",),
            ),
            (
                "After subtracting 4 from a number and multiplying the result by "
                "5, the answer is 80. What is the number?",
                ("number is 20",),
            ),
            (
                "A jacket costs $84. A 15% discount is applied, then 7% sales "
                "tax is charged on the discounted price. What is the final cost?",
                ("$76.40",),
            ),
        )
        for prompt, fragments in cases:
            with self.subTest(prompt=prompt):
                attempt = self.certified(prompt)
                for fragment in fragments:
                    self.assertIn(fragment, attempt.answer)

    def test_probability_adds_decimal_only_when_exactly_terminating(self) -> None:
        nonterminating = self.certified(
            "A bag has 5 red and 3 blue balls. Two are drawn without replacement. "
            "What is the probability both are red?"
        )
        terminating = self.certified(
            "A bag has 3 red and 1 blue balls. Two are drawn without replacement. "
            "What is the probability both are red?"
        )
        self.assertIn("5/14", nonterminating.answer)
        self.assertNotIn("0.", nonterminating.answer)
        self.assertIn("1/2 = 0.5", terminating.answer)

    def test_recipe_proportion_returns_quantity_and_cost(self) -> None:
        attempt = self.certified(
            "A recipe requires 3/4 cup of sugar for 12 cookies. How much sugar is "
            "needed for 30 cookies? If sugar costs $2.40 per cup, what is the "
            "total cost of sugar for 30 cookies?"
        )
        self.assertIn("1.875 cups", attempt.answer)
        self.assertIn("$4.50", attempt.answer)

    def test_whole_box_cost_uses_ceiling(self) -> None:
        attempt = self.certified(
            "A 7 m by 5 m floor uses boxes covering 4 m² each. Whole boxes cost "
            "$12 apiece. How many boxes are needed, and what is their total cost?"
        )
        self.assertIn("9 whole boxes", attempt.answer)
        self.assertIn("$108.00", attempt.answer)

    def test_arithmetic_ambiguity_and_semantic_drift_are_not_certified(self) -> None:
        unsupported = (
            # The supported rule deliberately will not reinterpret "original".
            "A depot has 100 units. It sells 20% of original stock, then ships 5. "
            "How many units remain?",
            # The question unit conflicts with the quantity unit.
            "A depot has 100 units. It sells 20% of them. How many boxes remain?",
            # Taxing the original price is a different equation.
            "An item costs $200.00. A 15% discount is applied, then 8% sales tax "
            "is charged on the original price. What is the final price?",
            # Repeated semantic references disagree.
            "A recipe requires 3/4 cup of sugar for 12 cookies. How much flour is "
            "needed for 30 cookies? If sugar costs $2.40 per cup, what is the "
            "total cost of sugar for 30 cookies?",
            # The amount is recurring and no rounding contract is supplied.
            "A recipe requires 1 cup of sugar for 3 cookies. How much sugar is "
            "needed for 1 cookies? If sugar costs $2.40 per cup, what is the "
            "total cost of sugar for 1 cookies?",
            # A negative inventory state is physically invalid.
            "A depot has 10 units. It sells 20% of them, then ships 20. "
            "How many units remain?",
        )
        for prompt in unsupported:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_new_math_grammars_abstain_on_semantic_drift(self) -> None:
        unsupported = (
            # The charge period must agree with the stated price period.
            "A software plan costs $18.00 per month. A customer receives a 25% "
            "discount, then pays 8% sales tax on the discounted price. What is "
            "the final weekly charge? Show the calculation briefly.",
            # Tax on the original price is a different equation.
            "A software plan costs $18.00 per month. A customer receives a 25% "
            "discount, then pays 8% sales tax on the original price. What is "
            "the final monthly charge? Show the calculation briefly.",
            # Invalid discount percentages must not reach the solver.
            "A software plan costs $18.00 per month. A customer receives a 125% "
            "discount, then pays 8% sales tax on the discounted price. What is "
            "the final monthly charge? Show the calculation briefly.",
            # A final interval cannot be longer than the full pumping interval.
            "A tank initially contains 120 litres. A pump adds 18 litres per "
            "minute for 35 minutes. During the final 40 minutes, a leak "
            "simultaneously drains 4 litres per minute. How many litres are in "
            "the tank at the end?",
            # Repeated physical units must agree.
            "A tank initially contains 120 litres. A pump adds 18 gallons per "
            "minute for 35 minutes. During the final 20 minutes, a leak "
            "simultaneously drains 4 litres per minute. How many litres are in "
            "the tank at the end?",
            # A physically negative final quantity is not certified.
            "A tank initially contains 1 litre. A pump adds 1 litre per minute "
            "for 2 minutes. During the final 2 minutes, a leak simultaneously "
            "drains 5 litres per minute. How many litres are in the tank at the "
            "end?",
            # Three-way allocation is outside the exactly-two grammar.
            "A 640-square-metre community garden uses 35% of its area for "
            "vegetables. The remaining area is divided equally between flowers, "
            "paths, and seating. How many square metres are used for flowers?",
            # A second conjunction cannot be hidden inside the second share.
            "A 640-square-metre community garden uses 35% of its area for "
            "vegetables. The remaining area is divided equally between flowers "
            "and paths and seating. How many square metres are used for flowers?",
            # The requested category must be one of the two remainder shares.
            "A 640-square-metre community garden uses 35% of its area for "
            "vegetables. The remaining area is divided equally between flowers "
            "and paths. How many square metres are used for vegetables?",
            # Duplicate remainder categories are not two distinct shares.
            "A 640-square-metre community garden uses 35% of its area for "
            "vegetables. The remaining area is divided equally between flowers "
            "and flowers. How many square metres are used for flowers?",
        )
        for prompt in unsupported:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_general_math_grammars_fail_closed_on_invalid_semantics(self) -> None:
        unsupported = (
            "A recipe needs 3/4 cup sugar for 12 cookies. How many grams for 30 "
            "cookies, and at $2.40 per cup what is the cost?",
            "A recipe needs 1 cup sugar for 0 cookies. How many cups for 30 "
            "cookies, and at $2.40 per cup what is the cost?",
            "An account has $1,000 and grows by 5% annually for 2.5 years. What "
            "is the balance?",
            "An account has $1,000 and grows by 5% annually for 2 years. What is "
            "the final population?",
            "A town has 100 residents and grows by 1% one year and 1% the next. "
            "What is the final population?",
            "A cyclist travels 18 km per hour for 2 hours, then 12 miles per hour "
            "for 1 hour. What is the total distance?",
            "A cyclist travels 18 km per hour for 2 minutes, then 12 km per hour "
            "for 1 minute. What is the total distance?",
            "A bag has 5 red and 3 blue balls. Two are drawn with replacement. "
            "What is the probability both are red?",
            "A bag has 1 red and 3 blue balls. Two are drawn without replacement. "
            "What is the probability both are red?",
            "A bag has 5 red and 3 red balls. Two are drawn without replacement. "
            "What is the probability both are red?",
            "A service charges $10 for the first 5 units and $3 for each "
            "additional unit. What does 4 units cost?",
            "A service charges $10 for the first 5 units and $3 for each "
            "additional hour. What does 12 units cost?",
            "After adding 7 from a number and tripling the result, the answer is "
            "45. What is the number?",
            "After adding 1 to a number and multiplying the result by 3, the "
            "answer is 2. What is the number?",
        )
        for prompt in unsupported:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))


class DeterministicLogicTests(unittest.TestCase):
    def test_unique_ownership_question(self) -> None:
        attempt = solve_deterministic(
            "Three friends, Sam, Jo, and Lee, each own a different pet: cat, dog, "
            "bird. Sam does not own the bird. Jo owns the dog. Who owns the cat?"
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertTrue(attempt.certified)
        self.assertEqual(attempt.category, Category.LOGIC)
        self.assertEqual(attempt.answer, "Sam owns the cat.")

    def test_unique_complete_assignment_preserves_declared_order(self) -> None:
        attempt = solve_deterministic(
            "Ava, Ben, and Cleo each own a different pet: cat, dog, or bird. "
            "Ava owns the cat. Ben owns the dog. Cleo does not own the cat. "
            "Determine every owner's pet; answer as name=pet assignments."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "Ava=cat; Ben=dog; Cleo=bird.")

    def test_color_assignment_variant(self) -> None:
        attempt = solve_deterministic(
            "Uma, Vik, and Wren each choose a different color: red, blue, green. "
            "Uma chose red; Vik chose blue. Give all name=color assignments."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "Uma=red; Vik=blue; Wren=green.")

    def test_underdetermined_contradictory_or_unparsed_logic_returns_none(self) -> None:
        unsafe = (
            "Sam, Jo, and Lee each own a different pet: cat, dog, bird. "
            "Sam does not own the bird. Who owns the cat?",
            "Sam, Jo, and Lee each own a different pet: cat, dog, bird. "
            "Sam owns the cat. Sam owns the dog. Who owns the cat?",
            "Three friends, Sam and Jo, each own a different pet: cat, dog. "
            "Sam owns the cat. Who owns the dog?",
            "Sam, Jo, and Lee each own a different pet: cat, dog, bird. "
            "Sam sits next to Jo. Jo owns the dog. Who owns the cat?",
            "Sam, Jo, and Lee each own a different pet: cat, dog, bird. "
            "Jo owns the dog. Who owns the cat? Determine every owner's pet.",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_count_declared_order_with_fixed_and_immediate_clues(self) -> None:
        attempt = solve_deterministic(
            "Four runners finished in distinct positions. Talia finished first. "
            "Omar finished fourth. Priya finished immediately before Quinn. "
            "Give the complete order from first to fourth."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.category, Category.LOGIC)
        self.assertTrue(attempt.certified)
        self.assertEqual(attempt.answer, "1. Talia; 2. Priya; 3. Quinn; 4. Omar.")
        self.assertIn("unique exhaustive", " ".join(attempt.evidence))

    def test_named_order_with_before_and_after_clues(self) -> None:
        attempt = solve_deterministic(
            "Ava, Bex, and Cy each occupy distinct positions. Ava placed second. "
            "Bex is before Ava. Cy is after Ava. Give the complete order from "
            "first to third."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "1. Bex; 2. Ava; 3. Cy.")

    def test_count_and_names_order_with_immediately_after(self) -> None:
        attempt = solve_deterministic(
            "Four runners—Luz, Mira, Niko, and Oren—finished in distinct positions. "
            "Luz finished first. Oren finished fourth. Niko finished immediately "
            "after Mira. Provide the full finishing order from first to last."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "1. Luz; 2. Mira; 3. Niko; 4. Oren.")

    def test_order_ambiguity_contradictions_and_unknown_text_are_rejected(self) -> None:
        unsafe = (
            # B and C can be swapped.
            "Four runners finished in distinct positions. Ari finished first. "
            "Dara finished fourth. Bex is before Dara. Cy is before Dara. "
            "Give the complete order from first to fourth.",
            # One runner cannot occupy two fixed positions.
            "Three runners finished in distinct positions. Ari finished first. "
            "Ari finished third. Bex finished second. Give the complete order "
            "from first to third.",
            # The before relation contains a cycle.
            "Three runners finished in distinct positions. Ari is before Bex. "
            "Bex is before Cy. Cy is before Ari. Give the complete order from "
            "first to third.",
            # The declared count and discovered set disagree.
            "Four runners finished in distinct positions. Ari finished first. "
            "Bex finished second. Cy finished third. Give the complete order "
            "from first to fourth.",
            # An endpoint inconsistent with the declared domain is unsafe.
            "Four runners finished in distinct positions. Ari finished first. "
            "Dara finished fourth. Bex finished immediately before Cy. Give the "
            "complete order from first to fifth.",
            # A clue outside the closed grammar must not be ignored.
            "Three runners finished in distinct positions. Ari finished first. "
            "Bex dislikes Cy. Cy finished third. Give the complete order from "
            "first to third.",
            # A name absent from the declared list cannot silently expand it.
            "Ari, Bex, and Cy each occupy distinct positions. Ari finished first. "
            "Dara finished third. Bex is before Cy. Give the complete order from "
            "first to third.",
            # The requested answer is not a complete order.
            "Three runners finished in distinct positions. Ari finished first. "
            "Bex finished second. Cy finished third. Who finished first?",
            # Multiple output requests are treated as an ambiguous contract.
            "Three runners finished in distinct positions. Ari finished first. "
            "Bex finished second. Cy finished third. Give the complete order from "
            "first to third. Provide the full order.",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_once_each_processing_order_is_exhaustively_solved(self) -> None:
        attempt = solve_deterministic(
            "Four laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before M, and L is before K. "
            "What is the unique processing order?"
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "L, K, N, M.")
        self.assertIn("unique exhaustive", " ".join(attempt.evidence))

    def test_processing_order_requires_full_grammar_and_unique_solution(self) -> None:
        unsafe = (
            # L and K remain interchangeable, despite the question claiming uniqueness.
            "Four laboratory samples L, K, N, and M are processed once each. "
            "N is immediately before M, L is before N, and K is before N. "
            "What is the unique processing order?",
            # The declared count and declared names disagree.
            "Five laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before M, and L is before K. "
            "What is the unique processing order?",
            # A self relation cannot be a valid clue.
            "Four laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before N, and L is before K. "
            "What is the unique processing order?",
            # Unknown names cannot silently expand the domain.
            "Four laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before M, and X is before K. "
            "What is the unique processing order?",
            # Unsupported natural-language relations must not be ignored.
            "Four laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before M, and L is next to K. "
            "What is the unique processing order?",
            # Extra output instructions lie outside this closed prompt contract.
            "Four laboratory samples L, K, N, and M are processed once each. "
            "M is after K, N is immediately before M, and L is before K. "
            "What is the unique processing order? Explain why.",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_past_tense_choice_bijection_handles_inverse_clues(self) -> None:
        attempt = solve_deterministic(
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea did not choose tea, Sol did not choose water, cocoa "
            "was not Rhea's drink, and Tari did not choose cocoa. Which drink "
            "did each person choose?"
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "Rhea=water; Sol=cocoa; Tari=tea.")
        self.assertIn("unique exhaustive", " ".join(attempt.evidence))

    def test_choice_bijection_rejects_ambiguity_and_unparsed_clues(self) -> None:
        unsafe = (
            # The all-different constraint plus one exclusion has several solutions.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea did not choose tea. Which drink did each person choose?",
            # Directly contradictory facts have no solution.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea chose tea, Rhea did not choose tea, and Sol chose "
            "water. Which drink did each person choose?",
            # The inverse clue's noun must agree with the declared domain label.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea did not choose tea, Sol did not choose water, cocoa "
            "was not Rhea's snack, and Tari did not choose cocoa. Which drink "
            "did each person choose?",
            # Unknown people and items are rejected rather than added to a domain.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Uma chose cocoa, Rhea chose water, and Tari chose tea. "
            "Which drink did each person choose?",
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea chose juice, Sol chose cocoa, and Tari chose tea. "
            "Which drink did each person choose?",
            # Unsupported clue wording cannot be skipped.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea dislikes tea, Sol chose cocoa, and Tari chose tea. "
            "Which drink did each person choose?",
            # The output query must request the declared assignment type.
            "Rhea, Sol, and Tari each chose a different drink: cocoa, tea, or "
            "water. Rhea chose water, Sol chose cocoa, and Tari chose tea. "
            "Which snack did each person choose?",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_numbered_truth_count_holder_is_exhaustively_solved(self) -> None:
        cases = (
            (
                "Exactly one of Arlo, Bex, and Cyra has the amber token. "
                "Statement 1: the amber token is with Arlo. "
                "Statement 2: the amber token is with Cyra. "
                "Statement 3: the amber token is not with Bex. "
                "Exactly 0 of these statements are true. Who has the amber token? "
                "Answer holder=name.",
                "holder=Bex",
            ),
            (
                "Exactly one of Dena, Eli, Faro, and Gwen has a map. "
                "Statement 1: the map is not with Dena. "
                "Statement 2: the map is not with Eli. "
                "Statement 3: the map is not with Faro. "
                "Statement 4: the map is with Gwen. Exactly 4 of these statements "
                "are true. Who has the map?",
                "Gwen has the map.",
            ),
        )
        for prompt, expected in cases:
            with self.subTest(expected=expected):
                attempt = solve_deterministic(prompt)
                self.assertIsNotNone(attempt)
                assert attempt is not None
                self.assertTrue(attempt.certified)
                self.assertEqual(attempt.answer, expected)

    def test_numbered_truth_count_holder_fails_closed(self) -> None:
        unsafe = (
            "Exactly one of Arlo, Arlo, and Cyra has the token. Statement 1: the "
            "token is with Arlo. Exactly 1 of these statements are true. Who has "
            "the token?",
            "Exactly one of Arlo, Bex, and Cyra has the token. Statement 1: the "
            "token is with Dara. Exactly 1 of these statements are true. Who has "
            "the token?",
            "Exactly one of Arlo, Bex, and Cyra has the token. Statement 1: the "
            "token is with Arlo. Statement 3: the token is not with Bex. Exactly "
            "1 of these statements are true. Who has the token?",
            "Exactly one of Arlo, Bex, and Cyra has the token. Statement 1: the "
            "token is with Arlo. Statement 2: the token is with Bex. Exactly 1 of "
            "these statements are true. Who has the token?",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_exactly_one_true_culprit_is_truth_tabled_exhaustively(self) -> None:
        attempt = solve_deterministic(
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Four "
            "statements were made: (1) 'Bram took it.' (2) 'Cleo took it.' "
            "(3) 'The culprit is not Bram.' (4) 'The culprit is not Ada.' "
            "Exactly one statement is true. Who took the badge?"
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.answer, "culprit=Ada.")
        self.assertIn("all 3 declared culprits", " ".join(attempt.evidence))

    def test_culprit_truth_table_rejects_nonunique_and_malformed_cases(self) -> None:
        unsafe = (
            # Either Ada or Bram makes exactly one direct accusation true.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Two "
            "statements were made: (1) 'Ada took it.' (2) 'Bram took it.' "
            "Exactly one statement is true. Who took the badge?",
            # Every candidate makes two of these three exclusions true.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Three "
            "statements were made: (1) 'The culprit is not Ada.' (2) 'The "
            "culprit is not Bram.' (3) 'The culprit is not Cleo.' Exactly one "
            "statement is true. Who took the badge?",
            # The declared statement count must match the enumerated statements.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Three "
            "statements were made: (1) 'Bram took it.' (2) 'The culprit is not "
            "Ada.' Exactly one statement is true. Who took the badge?",
            # Numbering must be complete and sequential.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Two "
            "statements were made: (1) 'Bram took it.' (3) 'The culprit is not "
            "Ada.' Exactly one statement is true. Who took the badge?",
            # A statement about someone outside the declared suspect set is invalid.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Two "
            "statements were made: (1) 'Dara took it.' (2) 'The culprit is not "
            "Ada.' Exactly one statement is true. Who took the badge?",
            # Unsupported statement semantics fail closed.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Two "
            "statements were made: (1) 'Bram saw it.' (2) 'The culprit is not "
            "Ada.' Exactly one statement is true. Who took the badge?",
            # The queried object must be the object declared in the setup.
            "A badge was taken by exactly one of Ada, Bram, and Cleo. Two "
            "statements were made: (1) 'Bram took it.' (2) 'The culprit is not "
            "Ada.' Exactly one statement is true. Who took the wallet?",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))


class DeterministicDebugTests(unittest.TestCase):
    def test_first_element_max_bug_is_repaired_and_verified(self) -> None:
        attempt = try_deterministic(
            "This function should return the max of a list but has a bug: "
            "def get_max(nums): return nums[0]. Find and fix it."
        )
        self.assertIsNotNone(attempt)
        assert attempt is not None
        self.assertEqual(attempt.category, Category.DEBUG)
        self.assertTrue(attempt.certified)
        self.assertIn("return max(nums)", attempt.answer)
        self.assertIn("compiled", " ".join(attempt.evidence))

    def test_even_predicate_and_empty_average_exact_repairs(self) -> None:
        even = solve_deterministic(
            "Fix this function so it returns only even values:\n\n"
            "def evens(nums):\n    return [n for n in nums if n % 2]"
        )
        average = solve_deterministic(
            "Fix average so an empty list returns 0 instead of crashing:\n\n"
            "def average(nums):\n    return sum(nums) / len(nums)"
        )
        self.assertIsNotNone(even)
        self.assertIsNotNone(average)
        assert even is not None and average is not None
        self.assertIn("n % 2 == 0", even.answer)
        self.assertIn("if nums else 0", average.answer)

    def test_loop_early_return_and_counter_reset_exact_repairs(self) -> None:
        total = solve_deterministic(
            "Fix this function so it sums every number, returning 0 for an empty list:\n\n"
            "def total(nums):\n"
            "    result = 0\n"
            "    for n in nums:\n"
            "        result += n\n"
            "        return result"
        )
        counter = solve_deterministic(
            "Fix this function so it counts every occurrence of target:\n\n"
            "def count_items(values, target):\n"
            "    count = 0\n"
            "    for value in values:\n"
            "        count = int(value == target)\n"
            "    return count"
        )
        self.assertIsNotNone(total)
        self.assertIsNotNone(counter)
        assert total is not None and counter is not None
        self.assertIn("    return result", total.answer)
        self.assertIn("if value == target", counter.answer)
        self.assertIn("count += 1", counter.answer)

    def test_chunk_tail_nearest_zero_and_interleave_repairs_are_verified(self) -> None:
        chunk = solve_deterministic(
            "This function should return sums of consecutive chunks of a positive size, "
            "including a final shorter chunk, but it drops data:\n\n"
            "def chunk_sums(values, size):\n"
            "    return [sum(values[i:i + size]) for i in range(0, len(values) - size, size)]\n\n"
            "Find the bug and provide a corrected implementation."
        )
        nearest = solve_deterministic(
            "For a non-empty list of numbers, this function should return the value nearest "
            "zero and prefer the positive value on an equal-distance tie, but it is wrong:\n\n"
            "def nearest_to_zero(values):\n"
            "    return min(values)\n\n"
            "Find the bug and provide a corrected implementation."
        )
        interleave = solve_deterministic(
            "This function should alternate elements from two lists and then append any leftovers "
            "from the longer list, but zip truncates the result:\n\n"
            "def interleave(left, right):\n"
            "    return [value for pair in zip(left, right) for value in pair]\n\n"
            "Find the bug and provide a corrected implementation."
        )

        self.assertIsNotNone(chunk)
        self.assertIsNotNone(nearest)
        self.assertIsNotNone(interleave)
        assert chunk is not None and nearest is not None and interleave is not None
        self.assertIn("range(0, len(values), size)", chunk.answer)
        self.assertIn("key=lambda value: (abs(value), -value)", nearest.answer)
        self.assertIn("range(max(len(left), len(right)))", interleave.answer)
        for attempt in (chunk, nearest, interleave):
            self.assertTrue(attempt.certified)
            self.assertIn("edge cases", " ".join(attempt.evidence))

    def test_new_debug_repairs_preserve_supplied_function_signatures(self) -> None:
        chunk = solve_deterministic(
            "The function must return sums of consecutive chunks of a positive chunk size, "
            "retaining the last partial chunk:\n\n"
            "def grouped_totals(items, width):\n"
            "    return [sum(items[j:j + width]) for j in range(0, len(items) - width, width)]\n\n"
            "Correct the implementation."
        )
        nearest = solve_deterministic(
            "For a nonempty sequence of numbers, return the value closest to zero; on a tie, "
            "choose the positive value:\n\n"
            "def closest(samples):\n"
            "    return min(samples)\n\n"
            "Correct the implementation."
        )
        interleave = solve_deterministic(
            "Interleave items from two sequences and preserve the remaining items from the longer "
            "sequence:\n\n"
            "def weave(first, second):\n"
            "    return [item for pair in zip(first, second) for item in pair]\n\n"
            "Correct the implementation."
        )

        self.assertIsNotNone(chunk)
        self.assertIsNotNone(nearest)
        self.assertIsNotNone(interleave)
        assert chunk is not None and nearest is not None and interleave is not None
        self.assertIn("def grouped_totals(items, width):", chunk.answer)
        self.assertIn("def closest(samples):", nearest.answer)
        self.assertIn("def weave(first, second):", interleave.answer)

    def test_new_debug_repairs_fail_closed_on_ambiguous_specs_and_ast_near_misses(self) -> None:
        unsafe = (
            # The required final partial-chunk behavior is absent.
            "Return sums of consecutive chunks of a positive size:\n\n"
            "def chunk_sums(values, size):\n"
            "    return [sum(values[i:i + size]) for i in range(0, len(values) - size, size)]",
            # A second requirement is outside the certified positive-size contract.
            "Return sums of consecutive chunks of a positive size, including the final partial "
            "chunk, and also return [] for a zero size:\n\n"
            "def chunk_sums(values, size):\n"
            "    return [sum(values[i:i + size]) for i in range(0, len(values) - size, size)]",
            # Similar syntax, but the original computation is not the exact dropped-tail bug.
            "Return sums of consecutive chunks of a positive size, including the final partial chunk:\n\n"
            "def chunk_sums(values, size):\n"
            "    return [sum(values[i:i + size]) for i in range(0, len(values) - size + 1, size)]",
            # Nearest-zero without the tie contract is under-specified.
            "For a non-empty list, return the value nearest zero:\n\n"
            "def nearest(values):\n"
            "    return min(values)",
            # Empty-input behavior is an unsupported extra contract.
            "For a non-empty list, return the value nearest zero and prefer positive on a tie; "
            "also return None for an empty list:\n\n"
            "def nearest(values):\n"
            "    return min(values)",
            # The buggy expression has extra behavior and is not exact.
            "For a non-empty list, return the value nearest zero and prefer positive on a tie:\n\n"
            "def nearest(values):\n"
            "    return min(values) + 1",
            # Interleaving without remainder semantics is under-specified.
            "Alternate elements from two lists:\n\n"
            "def interleave(left, right):\n"
            "    return [value for pair in zip(left, right) for value in pair]",
            # Padding is outside the supported leftovers contract.
            "Alternate elements from two lists and append leftovers from the longer list; also pad "
            "with None:\n\n"
            "def interleave(left, right):\n"
            "    return [value for pair in zip(left, right) for value in pair]",
            # A parseable top-level tail must not be silently discarded.
            "Return sums of consecutive chunks of a positive size, including the final partial chunk:\n\n"
            "def chunk_sums(values, size):\n"
            "    return [sum(values[i:i + size]) for i in range(0, len(values) - size, size)]\n"
            "danger = 1",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_code_near_misses_and_extra_requirements_are_not_certified(self) -> None:
        unsafe = (
            "This function should return the max of a list: "
            "def get_max(nums): return nums[0] + 1. Find and fix it.",
            "This function should return the max and minimum of a list: "
            "def endpoint(nums): return nums[0]. Find and fix it.",
            "This function should return the max of a list, returning 0 when empty: "
            "def get_max(nums): return nums[0]. Find and fix it.",
            "Fix this function so it returns only even values:\n\n"
            "def evens(nums):\n    return [n for n in nums if n % 3]",
            "This function should return the max: def a(nums): return nums[0]. "
            "def b(nums): return nums[0].",
            "This function should return the max: def get_max(nums): return nums[0]; "
            "__import__('os').system('false')",
        )
        for prompt in unsafe:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))

    def test_non_objective_categories_and_bad_inputs_return_none(self) -> None:
        for prompt in (
            "What is the capital of Australia?",
            "Summarize this paragraph in one sentence: hello world.",
            "Classify the sentiment as Positive, Negative, or Neutral: great.",
            "",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve_deterministic(prompt))
        self.assertIsNone(solve_deterministic("x" * 20_001))


if __name__ == "__main__":
    unittest.main()

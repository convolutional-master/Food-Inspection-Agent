import unittest

from food_agent.inspector import LEAD, summary_is_acceptable
from food_agent.verdict import EXPIRED, IN_DATE, REVIEW


class SummaryGuard(unittest.TestCase):
    def test_plain_explanation_is_kept(self):
        self.assertTrue(summary_is_acceptable(
            "The printed date 2027-08-03 has not passed, and no visible spoilage was found.", "in date"))

    def test_empty_text_is_rejected(self):
        self.assertFalse(summary_is_acceptable("", "expired"))
        self.assertFalse(summary_is_acceptable("   ", "in date"))

    def test_text_that_contradicts_the_verdict_is_rejected(self):
        self.assertFalse(summary_is_acceptable("The food has expired.", "in date"))
        self.assertFalse(summary_is_acceptable("The date has passed.", "in date"))
        self.assertFalse(summary_is_acceptable("The item is still in date.", "expired"))
        self.assertFalse(summary_is_acceptable("The printed date has not passed.", "expired"))

    def test_review_may_mention_either_side_of_the_date(self):
        self.assertTrue(summary_is_acceptable(
            "Mould was seen on the food. The printed date has not passed.", "needs human review"))

    def test_safety_claims_are_rejected(self):
        for text in ("The date has not passed, so it is safe to eat.",
                     "The food is edible.",
                     "No mould was seen and the food is safe.",
                     "This does not show mould, which means it is harmless.",
                     "This food is unsafe.",
                     "The product is fit for consumption."):
            with self.subTest(text=text):
                self.assertFalse(summary_is_acceptable(text, "needs human review"))

    def test_denying_knowledge_of_safety_is_allowed(self):
        self.assertTrue(summary_is_acceptable(
            "The date has not passed. This check does not say the food is safe to eat.", "in date"))
        self.assertTrue(summary_is_acceptable(
            "Mould was seen. It cannot tell whether the food is safe.", "needs human review"))
        self.assertTrue(summary_is_acceptable(
            "This check only looks at the printed date and visible spoilage, not bacteria, smell, "
            "taste, or whether the food is safe to eat.", "expired"))

    def test_every_verdict_has_a_lead_written_by_code(self):
        self.assertEqual(set(LEAD), {IN_DATE, EXPIRED, REVIEW})


if __name__ == "__main__":
    unittest.main()

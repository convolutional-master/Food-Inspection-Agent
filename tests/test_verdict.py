import unittest
from datetime import date, timedelta

from food_agent.dates import parse_printed_date
from food_agent.verdict import EXPIRED, IN_DATE, LIMITS, REVIEW, SpoilageFinding, decide

TODAY = date(2026, 12, 30)
CLEAN = SpoilageFinding(checked=True, spoiled_fraction=0.0)
MOULDY = SpoilageFinding(checked=True, spoiled_fraction=0.12, regions=2)


def run(text, spoilage=None, today=TODAY, **kw):
    return decide(parse_printed_date(text, today), today, spoilage, **kw)


class DateOnly(unittest.TestCase):
    def test_expired(self):
        self.assertEqual(run("2021.08.03").verdict, EXPIRED)

    def test_in_date(self):
        v = run("2027.08.03", CLEAN)
        self.assertEqual(v.verdict, IN_DATE)
        self.assertEqual(v.date_iso, "2027-08-03")

    def test_the_printed_day_itself_is_still_in_date(self):
        self.assertEqual(run("2026.12.30", CLEAN).verdict, IN_DATE)
        self.assertEqual(run("2026.12.29", CLEAN).verdict, EXPIRED)

    def test_month_precision_runs_to_the_end_of_the_month(self):
        self.assertEqual(run("12/2026", CLEAN).verdict, IN_DATE)
        self.assertEqual(run("12/2026", CLEAN, today=date(2027, 1, 1)).verdict, EXPIRED)

    def test_unreadable(self):
        self.assertEqual(run("LOT A1", CLEAN).verdict, REVIEW)
        self.assertEqual(decide(None, TODAY, CLEAN).verdict, REVIEW)

    def test_no_year(self):
        self.assertEqual(run("03.11", CLEAN).verdict, REVIEW)

    def test_unreliable_reading(self):
        self.assertEqual(run("2027.08.03", CLEAN, read_confident=False).verdict, REVIEW)


class Ambiguous(unittest.TestCase):
    def test_readings_disagree(self):
        # 3 Feb 2027 is in date, 2 Mar 2027 is in date -> agree; pick a pair that straddles today.
        v = run("05/01/2027", CLEAN, today=date(2027, 3, 1))   # 5 Jan (expired) or 1 May (in date)
        self.assertEqual(v.verdict, REVIEW)
        self.assertIn("ambiguous", v.reasons[0])

    def test_readings_agree_expired(self):
        v = run("02/10/2023", CLEAN)
        self.assertEqual(v.verdict, EXPIRED)
        self.assertIn("either way", v.reasons[0])
        self.assertIsNone(v.date_iso)

    def test_readings_agree_in_date(self):
        self.assertEqual(run("02/10/2028", CLEAN).verdict, IN_DATE)

    def test_possible_missing_year_always_goes_to_review(self):
        self.assertEqual(run("12/22", CLEAN).verdict, REVIEW)


class Spoilage(unittest.TestCase):
    def test_spoilage_on_in_date_food(self):
        v = run("2027.08.03", MOULDY)
        self.assertEqual(v.verdict, REVIEW)
        self.assertIn("12%", v.reasons[0])

    def test_expired_wins_over_spoilage(self):
        self.assertEqual(run("2021.08.03", MOULDY).verdict, EXPIRED)

    def test_below_threshold(self):
        tiny = SpoilageFinding(checked=True, spoiled_fraction=0.004, regions=1)
        self.assertEqual(run("2027.08.03", tiny).verdict, IN_DATE)

    def test_no_food_photo(self):
        v = run("2027.08.03")
        self.assertEqual(v.verdict, IN_DATE)
        self.assertIn("No food photo was checked", v.reasons[-1])

    def test_spoilage_with_no_date(self):
        self.assertEqual(decide(None, TODAY, MOULDY).verdict, REVIEW)


class NeverSaysSafe(unittest.TestCase):
    def test_limits_always_attached(self):
        for text in ("2027.08.03", "2021.08.03", "LOT"):
            v = run(text, CLEAN)
            self.assertEqual(v.limits, LIMITS)
            self.assertNotIn("safe to eat.", " ".join(v.reasons))
            self.assertIn(v.verdict, (IN_DATE, EXPIRED, REVIEW))


class SecondLook(unittest.TestCase):
    """The planner's yes/no answer about the whole photo, and the three rules for using it."""

    def test_yes_alone_sends_to_review(self):
        v = run("2027.08.03", SpoilageFinding(checked=True, opinion=True, opinion_note="fuzzy white patch"))
        self.assertEqual(v.verdict, REVIEW)
        self.assertIn("fuzzy white patch", v.reasons[0])

    def test_yes_counts_even_when_no_food_was_outlined(self):
        self.assertEqual(run("2027.08.03", SpoilageFinding(checked=False, opinion=True)).verdict, REVIEW)

    def test_by_default_the_look_decides_and_the_outline_shows_where(self):
        no = SpoilageFinding(checked=True, spoiled_fraction=0.12, regions=2, opinion=False)
        v = run("2027.08.03", no)
        self.assertEqual(v.verdict, IN_DATE)
        self.assertFalse(v.spoilage_seen)
        self.assertIn("judged them not to be spoilage", " ".join(v.reasons))
        yes = SpoilageFinding(checked=True, spoiled_fraction=0.12, regions=2, opinion=True, opinion_note="mould")
        v = run("2027.08.03", yes)
        self.assertEqual(v.verdict, REVIEW)
        self.assertTrue(v.spoilage_seen)
        self.assertIn("12%", v.reasons[0])

    def test_an_outline_over_most_of_the_food_is_not_quoted_as_a_share(self):
        big = SpoilageFinding(checked=True, spoiled_fraction=0.9, regions=1, opinion=True, opinion_note="mould")
        v = run("2027.08.03", big)
        self.assertEqual(v.verdict, REVIEW)
        self.assertIn("unclear", v.reasons[0])
        self.assertNotIn("90%", v.reasons[0])

    def test_either_rule_lets_an_outline_flag_on_its_own(self):
        no = SpoilageFinding(checked=True, spoiled_fraction=0.12, regions=2, opinion=False)
        self.assertEqual(run("2027.08.03", no, flag_rule="either").verdict, REVIEW)
        self.assertEqual(run("2027.08.03", no, flag_rule="outline").verdict, REVIEW)

    def test_outline_rule_ignores_the_look(self):
        yes = SpoilageFinding(checked=True, spoiled_fraction=0.0, opinion=True)
        self.assertEqual(run("2027.08.03", yes, flag_rule="outline").verdict, IN_DATE)

    def test_without_an_answer_the_outline_decides(self):
        finding = SpoilageFinding(checked=True, spoiled_fraction=0.12, regions=2, opinion=None)
        self.assertEqual(run("2027.08.03", finding).verdict, REVIEW)

    def test_no_and_nothing_outlined_is_in_date(self):
        v = run("2027.08.03", SpoilageFinding(checked=True, opinion=False))
        self.assertEqual(v.verdict, IN_DATE)
        self.assertIn("No visible spoilage", " ".join(v.reasons))

    def test_expired_still_wins(self):
        self.assertEqual(run("2021.08.03", SpoilageFinding(checked=True, opinion=True)).verdict, EXPIRED)

    def test_no_answer_changes_nothing(self):
        self.assertEqual(run("2027.08.03", SpoilageFinding(checked=True, opinion=None)).verdict, IN_DATE)


class AgainstTheRealToday(unittest.TestCase):
    """The page never sends a compare date, so the rule is checked against the real today."""

    def setUp(self):
        self.today = date.today()

    def verdict(self, offset_days, fmt="%Y.%m.%d", spoilage=CLEAN):
        day = self.today + timedelta(days=offset_days)
        return decide(parse_printed_date(day.strftime(fmt), self.today), None, spoilage).verdict

    def test_a_date_before_today_is_never_in_date(self):
        for offset in (-1, -2, -7, -30, -365, -2000):
            for fmt in ("%Y.%m.%d", "%Y-%m-%d", "%d %b %Y", "%d/%m/%Y", "%d.%m.%y", "%m/%Y"):
                for spoilage in (None, CLEAN, MOULDY):
                    day = self.today + timedelta(days=offset)
                    if fmt == "%m/%Y" and (day.year, day.month) == (self.today.year, self.today.month):
                        continue          # a month-only date runs to the end of that month
                    with self.subTest(offset=offset, fmt=fmt):
                        self.assertNotEqual(self.verdict(offset, fmt, spoilage), IN_DATE)

    def test_today_and_later_are_in_date(self):
        for offset in (0, 1, 30, 400):
            for fmt in ("%Y.%m.%d", "%Y-%m-%d", "%d %b %Y"):
                with self.subTest(offset=offset, fmt=fmt):
                    self.assertEqual(self.verdict(offset, fmt), IN_DATE)

    def test_yesterday_is_expired(self):
        self.assertEqual(self.verdict(-1), EXPIRED)

    def test_no_compare_date_means_today(self):
        old = parse_printed_date("05/2022", self.today)
        self.assertEqual(decide(old, None, CLEAN).verdict, EXPIRED)
        self.assertEqual(decide(old, self.today, CLEAN).verdict, EXPIRED)


if __name__ == "__main__":
    unittest.main()

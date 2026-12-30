import unittest
from datetime import date

from food_agent.dates import (STATUS_AMBIGUOUS, STATUS_NO_YEAR, STATUS_OK, STATUS_UNREADABLE,
                              parse_printed_date)

REF = date(2026, 12, 30)


def isos(text, ref=REF):
    return sorted(it.iso for it in parse_printed_date(text, ref).interpretations)


class OneReading(unittest.TestCase):
    """Formats taken from the real ExpDate labels that have a single reading."""

    CASES = {
        "2021.08.03": "2021-08-03",
        "2021/08/05": "2021-08-05",
        "2021-11-30": "2021-11-30",
        "2021 08 24": "2021-08-24",
        "15.09.2024": "2024-09-15",      # 15 cannot be a month
        "18/05/2021": "2021-05-18",
        "30-09-2021": "2021-09-30",
        "25 08 2023": "2023-08-25",
        "26 MAR 2021": "2021-03-26",
        "AUG 13 2021": "2021-08-13",
        "22/MAY/2023": "2023-05-22",
        "29.JAN.2024": "2024-01-29",
        "APR-28-2023": "2023-04-28",
        "OCT.21.2021": "2021-10-21",
        "2021 JUN 12": "2021-06-12",
        "2022/JUN/14": "2022-06-14",
        "MAR/01/22": "2022-03-01",
        "MAY 22 21": "2021-05-22",
        "05/2022": "2022-05",
        "02.2023": "2023-02",
        "04-2023": "2023-04",
        "2022.04": "2022-04",
        "05 2024": "2024-05",
        "JUN 2023": "2023-06",
        "OCT.2021": "2021-10",
        "11/11/21": "2021-11-11",        # day and month are equal; 2011 is implausible
        "20210803": "2021-08-03",
        "15082021": "2021-08-15",
        "2021.19.05": "2021-05-19",      # year, day, month: only valid reading
        "09 OCT 21": "2021-10-09",       # 2009 is implausible
    }

    def test_cases(self):
        for text, expected in self.CASES.items():
            with self.subTest(text=text):
                parsed = parse_printed_date(text, REF)
                self.assertEqual(parsed.status, STATUS_OK, parsed.note)
                self.assertEqual(parsed.iso, expected)


class SeveralReadings(unittest.TestCase):
    def test_day_month_swap(self):
        parsed = parse_printed_date("02/10/2023", REF)
        self.assertEqual(parsed.status, STATUS_AMBIGUOUS)
        self.assertEqual(isos("02/10/2023"), ["2023-02-10", "2023-10-02"])

    def test_two_digit_year_first_or_last(self):
        # Korean labels print YY.MM.DD; European ones print DD.MM.YY.
        self.assertEqual(parse_printed_date("21.12.22", REF).status, STATUS_AMBIGUOUS)
        self.assertEqual(isos("21.12.22"), ["2021-12-22", "2022-12-21"])

    def test_compact_digits(self):
        self.assertEqual(isos("03082021"), ["2021-03-08", "2021-08-03"])

    def test_three_way(self):
        self.assertEqual(isos("09/06/25"), ["2025-06-09", "2025-09-06"])
        self.assertEqual(isos("10 06 21"), ["2021-06-10", "2021-10-06"])

    def test_month_year_or_day_month(self):
        for text in ("12/22", "07-21", "03.31", "JUN 23"):
            with self.subTest(text=text):
                parsed = parse_printed_date(text, REF)
                self.assertEqual(parsed.status, STATUS_AMBIGUOUS)
                self.assertIn("no year", parsed.note)

    def test_month_name_with_two_short_numbers(self):
        self.assertEqual(isos("21 OCT 22"), ["2021-10-22", "2022-10-21"])


class NoYear(unittest.TestCase):
    def test_day_month_only(self):
        # March 2011 is far outside a plausible shelf life, so this is a day and month.
        self.assertEqual(parse_printed_date("03.11", REF).status, STATUS_NO_YEAR)


class Unreadable(unittest.TestCase):
    def test_cases(self):
        for text in ("", "   ", "LOT A1", "no date visible", "2021.13.45", "32/13/2021", "99"):
            with self.subTest(text=text):
                self.assertEqual(parse_printed_date(text, REF).status, STATUS_UNREADABLE)


class SurroundingText(unittest.TestCase):
    def test_label_words_are_ignored(self):
        self.assertEqual(parse_printed_date("EXP 2021.08.03", REF).iso, "2021-08-03")
        self.assertEqual(parse_printed_date("BEST BEFORE: 26 MAR 2021", REF).iso, "2021-03-26")
        self.assertEqual(parse_printed_date("유통기한 2021.08.03 까지", REF).iso, "2021-08-03")

    def test_time_and_lot_numbers_do_not_join_the_date(self):
        self.assertEqual(parse_printed_date("2021.08.03 14:22", REF).iso, "2021-08-03")
        self.assertEqual(parse_printed_date("LOT 12 2021.08.03", REF).iso, "2021-08-03")
        self.assertEqual(parse_printed_date("03.11 2021.08.05", REF).iso, "2021-08-05")

    def test_comma(self):
        self.assertEqual(parse_printed_date("AUG 13, 2021", REF).iso, "2021-08-13")

    def test_no_separator_around_month_name(self):
        self.assertEqual(parse_printed_date("26MAR2021", REF).iso, "2021-03-26")


class Window(unittest.TestCase):
    def test_implausible_reading_is_kept_when_it_is_the_only_one(self):
        # 31 cannot be a month and 99 is not a day, so 2031 is not available: only 2005 remains.
        parsed = parse_printed_date("05.12.31", date(2060, 1, 1))
        self.assertTrue(parsed.interpretations)

    def test_last_good_day_of_month_precision(self):
        it = parse_printed_date("02.2024", REF).interpretations[0]
        self.assertEqual(it.last_good_day, date(2024, 2, 29))


if __name__ == "__main__":
    unittest.main()

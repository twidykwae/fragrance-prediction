"""Tests for the cleaning and the split. Run: python -m unittest discover -s tests"""

import unittest

import pandas as pd

from src.clean import clean, normalize_note, normalize_note_list
from src.split import split_data


class TestNormalizeNotes(unittest.TestCase):
    def test_lowercase_and_spaces(self):
        self.assertEqual(normalize_note("  Pink   Pepper "), "pink pepper")

    def test_trademark_symbols_are_removed(self):
        self.assertEqual(normalize_note("Patchouli Orpur®"), "patchouli orpur")
        self.assertEqual(normalize_note("Ambrofix™"), "ambrofix")

    def test_spelling_variants_are_merged(self):
        self.assertEqual(normalize_note("Cedar"), "cedarwood")
        self.assertEqual(normalize_note("Waterlily"), "water lily")
        self.assertEqual(normalize_note("Sourmilk"), "sour milk")
        self.assertEqual(normalize_note("Sour Milk"), "sour milk")
        self.assertEqual(normalize_note("Ambrox"), "ambroxan")

    def test_substrings_are_not_merged(self):
        self.assertEqual(normalize_note("Rosemary"), "rosemary")
        self.assertEqual(normalize_note("Tuberose"), "tuberose")
        self.assertEqual(normalize_note("Atlas cedar"), "atlas cedar")

    def test_note_list(self):
        self.assertEqual(normalize_note_list("Bergamot, Lemon"), "bergamot, lemon")
        # Cedar and Cedarwood become one note.
        self.assertEqual(normalize_note_list("Cedar, Musk, Cedarwood"), "cedarwood, musk")
        self.assertEqual(normalize_note_list(float("nan")), "")


class TestClean(unittest.TestCase):
    def setUp(self):
        columns = ["Name", "Brand", "Main_Accords", "Top_Notes", "Middle_Notes", "Base_Notes", "URL"]
        rows = [
            ["Good", "A", "Floral, Sweet", "Rose", "Jasmine", "Musk", "u1"],
            ["Good", "A", "Floral, Sweet", "Rose", "Jasmine", "Musk", "u1"],  # duplicate URL
            ["Name", "Brand", "Main Accords", "Top Notes", "Middle Notes", "Base Notes", "URL"],
            ["No notes", "B", "Woody", None, None, None, "u2"],
            ["No accords", "C", None, "Lemon", None, None, "u3"],
            ["Only synthetic", "D", "Synthetic", "Lemon", None, None, "u4"],
            ["Fallback", "E", "Synthetic, Woody", None, None, "Cedar", "u5"],
        ]
        self.raw = pd.DataFrame(rows, columns=columns)

    def test_bad_rows_are_dropped(self):
        out, log = clean(self.raw)
        self.assertEqual(list(out["name"]), ["Good", "Fallback"])
        self.assertEqual(log["dropped_header_rows"], 1)
        self.assertEqual(log["dropped_duplicate_urls"], 1)
        self.assertEqual(log["dropped_no_notes"], 1)
        self.assertEqual(log["dropped_no_family"], 2)

    def test_family_and_notes(self):
        out, log = clean(self.raw)
        self.assertEqual(list(out["family"]), ["floral", "woody"])
        self.assertEqual(out["base_notes"].iloc[1], "cedarwood")

    def test_accords_are_not_saved(self):
        out, log = clean(self.raw)
        self.assertNotIn("Main_Accords", out.columns)


class TestSplit(unittest.TestCase):
    def setUp(self):
        # 200 perfumes in two families. Each perfume has two versions (same name and brand).
        rows = []
        for i in range(200):
            family = "floral" if i % 2 == 0 else "woody"
            for version in range(2):
                rows.append({"name": f"Perfume {i}", "brand": "Brand", "family": family})
        self.df = pd.DataFrame(rows)

    def test_sizes_are_70_15_15(self):
        train, val, test = split_data(self.df)
        self.assertEqual(len(train) + len(val) + len(test), len(self.df))
        self.assertEqual(len(train), 280)
        self.assertEqual(len(val), 60)
        self.assertEqual(len(test), 60)

    def test_versions_of_one_perfume_stay_together(self):
        train, val, test = split_data(self.df)
        train_names = set(train["name"])
        val_names = set(val["name"])
        test_names = set(test["name"])
        self.assertEqual(train_names & val_names, set())
        self.assertEqual(train_names & test_names, set())
        self.assertEqual(val_names & test_names, set())

    def test_same_seed_gives_same_split(self):
        first_train, first_val, first_test = split_data(self.df)
        second_train, second_val, second_test = split_data(self.df)
        self.assertEqual(list(first_train.index), list(second_train.index))


if __name__ == "__main__":
    unittest.main()

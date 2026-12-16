"""Tests for the cleaning. Run: python -m unittest discover -s tests

The note tests check the functions in src/data/preprocess.py.
The file tests check data/processed/perfumes_clean.csv. Run python main.py first.
"""

import unittest

import pandas as pd

from src.data.family_map import FAMILIES
from src.data.preprocess import normalize_note, normalize_note_list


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


class TestCleanFile(unittest.TestCase):
    def setUp(self):
        self.clean = pd.read_csv("data/processed/perfumes_clean.csv", keep_default_na=False)

    def test_columns(self):
        expected = ["name", "brand", "concentration", "url", "top_notes", "mid_notes", "base_notes", "family",
                    "pure", "rating_count", "label_conflict"]
        self.assertEqual(list(self.clean.columns), expected)

    def test_rule_b_one_row_per_perfume_notes_and_family(self):
        # Concentrations of one perfume with the same notes and family are one row
        columns = ["name", "brand", "top_notes", "mid_notes", "base_notes", "family"]
        self.assertEqual(self.clean.duplicated(columns).sum(), 0)

    def test_name_has_no_concentration_at_the_end(self):
        # "Glicine Acca Kappa 2004 Eau de Parfum" must be stored as "Glicine"
        names_with_suffix = 0
        for name, concentrations in zip(self.clean["name"], self.clean["concentration"]):
            for concentration in concentrations.split("; "):
                if concentration != "" and name.endswith(" " + concentration):
                    names_with_suffix += 1
        # One perfume really has its concentration in its name
        self.assertLessEqual(names_with_suffix, 1)

    def test_rule_d_conflicts_are_flagged(self):
        notes = self.clean["top_notes"] + " # " + self.clean["mid_notes"] + " # " + self.clean["base_notes"]
        families_per_notes = notes.map(self.clean.groupby(notes)["family"].nunique())
        expected_flag = (families_per_notes > 1).astype(int)
        self.assertTrue((self.clean["label_conflict"] == expected_flag).all())

    def test_no_header_rows_and_no_duplicate_urls(self):
        self.assertEqual((self.clean["name"] == "Name").sum(), 0)
        self.assertEqual(self.clean["url"].duplicated().sum(), 0)

    def test_every_perfume_has_notes(self):
        all_notes = self.clean["top_notes"] + self.clean["mid_notes"] + self.clean["base_notes"]
        self.assertEqual((all_notes == "").sum(), 0)

    def test_every_perfume_has_one_of_the_six_families(self):
        self.assertEqual(self.clean["family"].isin(FAMILIES).sum(), len(self.clean))

    def test_notes_are_normalized(self):
        all_notes = self.clean["top_notes"] + ", " + self.clean["mid_notes"] + ", " + self.clean["base_notes"]
        self.assertEqual(all_notes.str.contains("®|™").sum(), 0)
        self.assertEqual((all_notes != all_notes.str.lower()).sum(), 0)


if __name__ == "__main__":
    unittest.main()

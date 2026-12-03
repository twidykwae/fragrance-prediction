"""Tests for the cleaning and the split. Run: python -m unittest discover -s tests

The note tests check the functions in src/utils.py.
The other tests check the files in data/processed/.
Run the pipeline first: python -m src.clean, then python -m src.split
"""

import unittest

import pandas as pd

from src.family_map import FAMILIES
from src.utils import make_folds, normalize_note, normalize_note_list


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
                    "family_ranking", "families", "label_conflict"]
        self.assertEqual(list(self.clean.columns), expected)

    def test_families_start_with_the_family(self):
        # The multi-label target always holds the single-label family first
        first = self.clean["families"].str.split("; ").str[0]
        self.assertTrue((first == self.clean["family"]).all())

    def test_family_ranking_starts_with_the_family(self):
        # The first family in the ranking is the target family
        first = self.clean["family_ranking"].str.split("; ").str[0]
        self.assertTrue((first == self.clean["family"]).all())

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

    def test_rule_d_conflicts_are_flagged_and_kept(self):
        notes = self.clean["top_notes"] + " # " + self.clean["mid_notes"] + " # " + self.clean["base_notes"]
        families_per_notes = notes.map(self.clean.groupby(notes)["family"].nunique())
        expected_flag = (families_per_notes > 1).astype(int)
        self.assertTrue((self.clean["label_conflict"] == expected_flag).all())
        conflicts = pd.read_csv("data/processed/label_conflicts.csv", keep_default_na=False)
        self.assertEqual(len(conflicts), self.clean["label_conflict"].sum())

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


class TestSplitFiles(unittest.TestCase):
    def setUp(self):
        self.clean = pd.read_csv("data/processed/perfumes_clean.csv", keep_default_na=False)
        self.train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
        self.val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
        self.test = pd.read_csv("data/processed/test.csv", keep_default_na=False)

    def test_every_perfume_is_in_one_split(self):
        total = len(self.train) + len(self.val) + len(self.test)
        self.assertEqual(total, len(self.clean))

    def test_sizes_are_70_15_15(self):
        self.assertAlmostEqual(len(self.train) / len(self.clean), 0.70, delta=0.01)
        self.assertAlmostEqual(len(self.val) / len(self.clean), 0.15, delta=0.01)
        self.assertAlmostEqual(len(self.test) / len(self.clean), 0.15, delta=0.01)

    def test_versions_of_one_perfume_stay_together(self):
        train_groups = set(self.train["name"].str.lower().str.strip() + " | " + self.train["brand"].str.lower().str.strip())
        val_groups = set(self.val["name"].str.lower().str.strip() + " | " + self.val["brand"].str.lower().str.strip())
        test_groups = set(self.test["name"].str.lower().str.strip() + " | " + self.test["brand"].str.lower().str.strip())
        self.assertEqual(train_groups & val_groups, set())
        self.assertEqual(train_groups & test_groups, set())
        self.assertEqual(val_groups & test_groups, set())

    def test_identical_notes_stay_together(self):
        # A flanker that copies a note list must not be in train and test at the same time
        note_sets = []
        for part in [self.train, self.val, self.test]:
            note_sets.append(set(part["top_notes"] + " # " + part["mid_notes"] + " # " + part["base_notes"]))
        self.assertEqual(note_sets[0] & note_sets[1], set())
        self.assertEqual(note_sets[0] & note_sets[2], set())
        self.assertEqual(note_sets[1] & note_sets[2], set())

    def test_cv_folds_keep_groups_apart(self):
        # One group (same perfume or identical notes) must never be in two folds
        folds = make_folds(self.train, 42)
        self.assertEqual(len(folds), 5)
        all_held = []
        for fit_rows, held_rows in folds:
            fit_groups = set(self.train["group"].iloc[fit_rows])
            held_groups = set(self.train["group"].iloc[held_rows])
            self.assertEqual(fit_groups & held_groups, set())
            all_held.extend(held_rows)
        # Every train row is held out exactly one time
        self.assertEqual(sorted(all_held), list(range(len(self.train))))

    def test_family_shares_are_the_same_in_each_split(self):
        clean_share = self.clean["family"].value_counts(normalize=True)
        for part in [self.train, self.val, self.test]:
            part_share = part["family"].value_counts(normalize=True)
            for family in FAMILIES:
                self.assertAlmostEqual(part_share[family], clean_share[family], delta=0.01)

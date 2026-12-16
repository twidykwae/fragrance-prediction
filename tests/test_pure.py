"""Tests for the pure perfumes and the split. Run: python -m unittest discover -s tests

Run python main.py first.
"""

import unittest

import pandas as pd

from src.data.family_map import ACCORD_TO_FAMILY, SIX_TO_FOUR
from src.features.build_features import split_notes
from src.models.train_model import make_folds


class TestPureData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pure = pd.read_csv("data/processed/perfumes_pure.csv", keep_default_na=False)
        cls.parts = {}
        for name in ["train", "val", "test"]:
            cls.parts[name] = pd.read_csv("data/processed/" + name + ".csv", keep_default_na=False)
        # The raw file gives an independent check of the accords
        raw = pd.read_csv("data/raw/parfumo_data_clean.csv", dtype=str)
        cls.raw = raw.drop_duplicates("URL").set_index("URL")

    def test_first_two_accords_share_one_family(self):
        # Only Parfumo rows can be checked against the raw Parfumo file.
        # The Fragrantica rows were checked when the Fragrantica file was made.
        parfumo = self.pure[self.pure["source"] == "parfumo"]
        for url, family_four in zip(parfumo["url"], parfumo["family_four"]):
            families = []
            for accord in self.raw.loc[url, "Main_Accords"].split(","):
                accord = accord.strip()
                if accord in ACCORD_TO_FAMILY:
                    families.append(SIX_TO_FOUR[ACCORD_TO_FAMILY[accord]])
            self.assertEqual(families[:2], [family_four, family_four])

    def test_enough_ratings_and_no_label_conflicts(self):
        self.assertGreaterEqual(self.pure["rating_count"].min(), 10)
        self.assertEqual(self.pure["label_conflict"].sum(), 0)

    def test_each_perfume_and_note_set_once(self):
        perfume = self.pure["name"].str.lower().str.strip() + " | " + self.pure["brand"].str.lower().str.strip()
        notes = self.pure["top_notes"] + " # " + self.pure["mid_notes"] + " # " + self.pure["base_notes"]
        self.assertFalse(perfume.duplicated().any())
        self.assertFalse(notes.duplicated().any())

    def test_all_stages_and_enough_notes(self):
        for top, mid, base in zip(self.pure["top_notes"], self.pure["mid_notes"], self.pure["base_notes"]):
            self.assertTrue(top != "" and mid != "" and base != "")
            self.assertGreaterEqual(len(split_notes(top)) + len(split_notes(mid)) + len(split_notes(base)), 4)

    def test_splits_do_not_overlap_and_are_70_15_15(self):
        train_urls = set(self.parts["train"]["url"])
        val_urls = set(self.parts["val"]["url"])
        test_urls = set(self.parts["test"]["url"])
        self.assertEqual(len(train_urls & val_urls), 0)
        self.assertEqual(len(train_urls & test_urls), 0)
        self.assertEqual(len(val_urls & test_urls), 0)
        self.assertEqual(len(train_urls) + len(val_urls) + len(test_urls), len(self.pure))
        self.assertAlmostEqual(len(train_urls) / len(self.pure), 0.70, delta=0.01)

    def test_family_shares_are_the_same_in_each_split(self):
        pure_share = self.pure["family_four"].value_counts(normalize=True)
        for name in self.parts:
            part_share = self.parts[name]["family_four"].value_counts(normalize=True)
            for family in pure_share.index:
                self.assertAlmostEqual(part_share[family], pure_share[family], delta=0.01)

    def test_cv_folds_hold_out_every_train_row_once(self):
        train = self.parts["train"]
        folds = make_folds(train)
        self.assertEqual(len(folds), 5)
        all_held = []
        for fit_rows, held_rows in folds:
            self.assertEqual(len(set(fit_rows) & set(held_rows)), 0)
            all_held.extend(held_rows)
        self.assertEqual(sorted(all_held), list(range(len(train))))


if __name__ == "__main__":
    unittest.main()

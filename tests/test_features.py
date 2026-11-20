"""Tests for the note features. Run: python -m unittest discover -s tests"""

import unittest

import pandas as pd

from src.utils import build_features, split_notes

TRAIN = pd.DataFrame({
    "top_notes": ["bergamot, lemon", "bergamot", "", "rose"],
    "mid_notes": ["rose", "rose, jasmine", "rose", ""],
    "base_notes": ["musk", "musk", "musk, vanilla", "musk"],
})
VAL = pd.DataFrame({
    "top_notes": ["bergamot, mango"],
    "mid_notes": ["rose"],
    "base_notes": ["oud"],
})


class TestFeatures(unittest.TestCase):
    def test_split_notes(self):
        self.assertEqual(split_notes("bergamot, lemon"), ["bergamot", "lemon"])
        self.assertEqual(split_notes(""), [])

    def test_columns_have_a_stage_prefix(self):
        X_train, X_val, names = build_features(TRAIN, VAL, ["top", "base"], 1)
        expected = ["top_bergamot", "top_lemon", "top_rose", "base_musk", "base_vanilla"]
        self.assertEqual(names, expected)

    def test_values_are_zero_or_one(self):
        X_train, X_val, names = build_features(TRAIN, VAL, ["top", "mid", "base"], 1)
        self.assertEqual(X_train.shape, (4, len(names)))
        self.assertEqual(X_train.max(), 1)
        # The first perfume has 4 notes: bergamot, lemon, rose, musk
        self.assertEqual(X_train[0].sum(), 4)

    def test_columns_come_from_train_only(self):
        X_train, X_val, names = build_features(TRAIN, VAL, ["top", "mid", "base"], 1)
        # mango and oud are only in val, so they get no column
        self.assertNotIn("top_mango", names)
        self.assertNotIn("base_oud", names)
        # The val perfume keeps only its known notes: top bergamot and mid rose
        self.assertEqual(X_val[0].sum(), 2)

    def test_rare_notes_are_dropped(self):
        X_train, X_val, names = build_features(TRAIN, VAL, ["top", "mid", "base"], 2)
        # Only notes in 2 or more train perfumes stay
        self.assertEqual(names, ["top_bergamot", "mid_rose", "base_musk"])

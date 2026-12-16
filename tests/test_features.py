"""Tests for the note features. Run: python -m unittest discover -s tests"""

import unittest

import pandas as pd

from src.features.build_features import make_note_counter, split_notes, stage_notes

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

    def test_stage_notes_adds_the_stage(self):
        joined = stage_notes(TRAIN, ["top", "base"])
        self.assertEqual(joined[0], "top_bergamot, top_lemon, base_musk")
        # An empty top stage adds nothing
        self.assertEqual(joined[2], "base_musk, base_vanilla")

    def test_values_are_zero_or_one(self):
        counter = make_note_counter(1)
        X_train = counter.fit_transform(stage_notes(TRAIN, ["top", "mid", "base"]))
        self.assertEqual(X_train.max(), 1)
        # The first perfume has 4 notes: bergamot, lemon, rose, musk
        self.assertEqual(X_train[0].sum(), 4)

    def test_columns_come_from_train_only(self):
        counter = make_note_counter(1)
        counter.fit(stage_notes(TRAIN, ["top", "mid", "base"]))
        names = list(counter.get_feature_names_out())
        # mango and oud are only in val, so they get no column
        self.assertNotIn("top_mango", names)
        self.assertNotIn("base_oud", names)
        # The val perfume keeps only its known notes: top bergamot and mid rose
        X_val = counter.transform(stage_notes(VAL, ["top", "mid", "base"]))
        self.assertEqual(X_val[0].sum(), 2)

    def test_rare_notes_are_dropped(self):
        counter = make_note_counter(2)
        counter.fit(stage_notes(TRAIN, ["top", "mid", "base"]))
        # Only notes in 2 or more train perfumes stay
        names = list(counter.get_feature_names_out())
        self.assertEqual(names, ["base_musk", "mid_rose", "top_bergamot"])

"""Tests for the accord -> family mapping. Run: python -m unittest discover -s tests"""

import unittest

from src.family_map import ACCORD_TO_FAMILY, FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import derive_families, derive_family, derive_family_ranking

# The 21 accords that occur in the Parfumo data.
ALL_ACCORDS = [
    "Floral", "Sweet", "Spicy", "Fresh", "Woody", "Fruity", "Citrus", "Green",
    "Synthetic", "Powdery", "Oriental", "Gourmand", "Aquatic", "Leathery",
    "Smoky", "Animal", "Resinous", "Earthy", "Chypre", "Creamy", "Fougère",
]


class TestFamilyMap(unittest.TestCase):
    def test_there_are_six_families(self):
        expected = ["floral", "woody", "fresh", "oriental", "gourmand", "green_aromatic"]
        self.assertEqual(sorted(FAMILIES), sorted(expected))

    def test_every_accord_has_a_family_except_synthetic(self):
        for accord in ALL_ACCORDS:
            if accord == "Synthetic":
                self.assertNotIn(accord, ACCORD_TO_FAMILY)
            else:
                self.assertIn(accord, ACCORD_TO_FAMILY)

    def test_first_accord_decides_the_family(self):
        self.assertEqual(derive_family("Floral, Sweet, Woody"), "floral")
        self.assertEqual(derive_family("Sweet, Floral"), "gourmand")

    def test_decisions_from_the_eda(self):
        self.assertEqual(derive_family("Fruity"), "fresh")
        self.assertEqual(derive_family("Green"), "green_aromatic")
        self.assertEqual(derive_family("Fougère"), "green_aromatic")
        self.assertEqual(derive_family("Spicy"), "oriental")

    def test_synthetic_falls_back_to_the_next_accord(self):
        self.assertEqual(derive_family("Synthetic, Woody, Fresh"), "woody")

    def test_family_ranking_keeps_order_and_skips_repeats(self):
        # Woody and Earthy are both woody, so woody is listed one time only
        self.assertEqual(derive_family_ranking("Woody, Sweet, Earthy, Floral"), "woody; gourmand; floral")
        self.assertEqual(derive_family_ranking("Synthetic, Fresh"), "fresh")
        self.assertEqual(derive_family_ranking(float("nan")), "")

    def test_families_use_the_first_two_accords(self):
        # A blend gets both families; the third accord is not used
        self.assertEqual(derive_families("Woody, Sweet, Floral"), "woody; gourmand")
        # Two accords of one family give one family
        self.assertEqual(derive_families("Woody, Earthy, Floral"), "woody")
        # Synthetic has no family, so it does not count as one of the two
        self.assertEqual(derive_families("Synthetic, Fresh, Floral"), "fresh; floral")
        self.assertEqual(derive_families("Floral"), "floral")
        self.assertEqual(derive_families(float("nan")), "")

    def test_every_family_has_one_of_the_four_edwards_families(self):
        self.assertEqual(sorted(SIX_TO_FOUR), sorted(FAMILIES))
        self.assertEqual(sorted(set(SIX_TO_FOUR.values())), sorted(FOUR_FAMILIES))
        self.assertEqual(SIX_TO_FOUR["gourmand"], "oriental")
        self.assertEqual(SIX_TO_FOUR["green_aromatic"], "fresh")

    def test_no_family_gives_none(self):
        self.assertIsNone(derive_family("Synthetic"))
        self.assertIsNone(derive_family("Main Accords"))
        self.assertIsNone(derive_family(float("nan")))

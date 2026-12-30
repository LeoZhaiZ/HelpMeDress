import unittest
from unittest.mock import patch

from scripts.expand_vit_triplets import ROLES, expand


def triplet(index):
    return {
        role: {"item_group_id": str(index), "image_path": f"{index}_{role}.jpg"}
        for role in ROLES
    }


class ExpandTripletsTests(unittest.TestCase):
    @patch("scripts.expand_vit_triplets.is_local", side_effect=lambda path: path.name != "1_positive.jpg")
    def test_keeps_pilot_and_skips_incomplete_and_duplicate_rows(self, local):
        source = [triplet(i) for i in range(5)] + [triplet(0)]
        pilot = [source[4]]
        result = expand(source, pilot, [], 4, 42)
        self.assertEqual(result, [source[i] for i in (0, 2, 3, 4)])
        with self.assertRaisesRegex(ValueError, "pilot triplet"):
            expand(source, [source[1]], [], 3, 42)
        with self.assertRaisesRegex(ValueError, "Only 4"):
            expand(source, pilot, [], 5, 42)

    @patch("scripts.expand_vit_triplets.is_local", return_value=True)
    def test_rejects_identity_overlap_even_for_a_negative(self, local):
        row = triplet(1)
        row["negative"]["item_group_id"] = "2"
        with self.assertRaisesRegex(ValueError, "tuning"):
            expand([row], [], [triplet(2)], 1, 42)

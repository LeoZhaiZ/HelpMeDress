import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.fit_vit_projection import fit_paired_projection, select_pairs


class PairedProjectionTests(unittest.TestCase):
    @patch("scripts.fit_vit_projection.is_local", side_effect=lambda path: path != "offline")
    def test_selects_unique_local_matches_without_reading_negatives(self, local):
        dataset = SimpleNamespace(
            triplets=[{"anchor": {"item_group_id": "shirt"}}] * 4,
            image_path=lambda i, role: {
                "anchor": ["user1", "user1", "user2", "user3"],
                "positive": ["shop1", "shop1", "offline", "shop1"],
            }[role][i],
        )
        self.assertEqual(select_pairs(dataset, set()), [0, 3])
        self.assertEqual(local.call_count, 5)
        with self.assertRaisesRegex(ValueError, "tuning"):
            select_pairs(dataset, {"shirt"})

    def test_retains_shared_signal_and_discards_reversed_feature(self):
        left = torch.tensor([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]])
        right = left * torch.tensor([1., -1.])
        center, weight = fit_paired_projection(left + 5, right + 5, 2, 0.1)
        torch.testing.assert_close(center, torch.tensor([5., 5.]))
        torch.testing.assert_close(left @ weight.T, right @ weight.T)
        self.assertGreater(weight[:, 0].norm().item(), 0)
        self.assertTrue(torch.isfinite(weight).all())

    def test_swapping_views_preserves_the_distance_metric(self):
        generator = torch.Generator().manual_seed(31)
        x = torch.randn(10, 5, generator=generator)
        y = x + torch.randn(10, 5, generator=generator)
        a, w = fit_paired_projection(x, y, 3, 0.001)
        b, v = fit_paired_projection(y, x, 3, 0.001)
        self.assertEqual(tuple(w.shape), (3, 5))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(w.T @ w, v.T @ v)

    def test_rejects_unaligned_pairs_and_degenerate_fits(self):
        x = torch.ones(4, 3)
        for y, ridge in ((x[:2], 0.1), (x, 0.1), (x, 0.), (x, float("nan"))):
            with self.subTest(ridge=ridge, shape=y.shape), self.assertRaises(ValueError):
                fit_paired_projection(x, y, 2, ridge)

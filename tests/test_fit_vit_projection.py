import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.fit_vit_projection import (
    collect_views, fit_multiview_projection, fit_paired_projection, projection_from_moments, select_pairs,
)


class PairedProjectionTests(unittest.TestCase):
    def test_higher_power_emphasizes_stable_cross_view_directions(self):
        center = torch.zeros(3, dtype=torch.double)
        scatter = torch.eye(3, dtype=torch.double)
        agreement = torch.diag(torch.tensor([-0.2, 0.25, 1.], dtype=torch.double))
        args = (center, scatter, agreement, 3, 0.001)
        _, original = projection_from_moments(*args)
        _, stronger = projection_from_moments(*args, agreement_power=1.5)
        for weight, ratio in ((original, 0.5), (stronger, 0.125)):
            norms = weight.norm(dim=0)
            self.assertEqual(norms[0], 0.)
            self.assertAlmostEqual((norms[1] / norms[2]).item(), ratio, places=6)
        for bad in (0, -1, math.inf, math.nan):
            with self.subTest(power=bad), self.assertRaisesRegex(ValueError, "power"):
                projection_from_moments(*args, agreement_power=bad)

    @patch("scripts.fit_vit_projection.is_local", side_effect=lambda path: path.name != "offline")
    def test_view_groups_only_use_train_identities_and_distinct_local_photos(self, local):
        train = [{"anchor": {"item_group_id": group}} for group in ("a", "b", "c")]
        rows = [
            {"item_group_id": group, "source_domain": domain, "image_path": image, "split": "train"}
            for group, domain, image in (
                ("a", "user", "u1"), ("a", "user", "u1"), ("a", "shop", "s1"),
                ("a", "shop", "s2"), ("b", "user", "u2"), ("b", "shop", "s3"),
                ("c", "shop", "offline"), ("c", "user", "u3"),
                ("tuning", "user", "u4"), ("tuning", "shop", "s4"),
            )
        ]
        groups = collect_views(rows, train, {"tuning"})
        self.assertEqual([(len(u), len(s)) for u, s in groups], [(1, 2), (1, 1)])
        with self.assertRaisesRegex(ValueError, "tuning"):
            collect_views(rows, train, {"a"})
        with self.assertRaisesRegex(ValueError, "training images"):
            collect_views(rows + [dict(rows[0], split="validation")], train, set())

    def test_grouped_fit_matches_explicit_user_shop_combinations(self):
        generator = torch.Generator().manual_seed(42)
        features = {i: torch.randn(6, generator=generator) for i in range(10)}
        groups = [([0, 1], [2, 3, 4]), ([5], [6]), ([7], [8, 9])]
        for balance in (False, True):
            # Repeat to six pairs per garment for the balanced reference.
            pairs = []
            for users, shops in groups:
                matches = [(a, b) for a in users for b in shops]
                copies = 6 // len(matches) if balance else 1
                pairs.extend(matches * copies)
            left, right = (torch.stack([features[p[i]] for p in pairs]) for i in (0, 1))
            expected_center, expected = fit_paired_projection(left, right, 3, 0.001)
            center, actual = fit_multiview_projection(groups, features, 3, 0.001, balance=balance)
            with self.subTest(balance=balance):
                torch.testing.assert_close(center, expected_center)
                # Compare the metric since eigenvector signs can flip.
                torch.testing.assert_close(actual.T @ actual, expected.T @ expected)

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

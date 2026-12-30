import unittest
from unittest.mock import patch

import torch

from scripts.train_clip_triplet import (
    CategoryBatchSampler,
    batch_softmax_loss,
    choose_in_batch_negatives,
    choose_subset_indexes,
    collate_triplets,
    parse_args,
    validate_mining_labels,
    whiten_training_pairs,
)


class TrainClipTripletTests(unittest.TestCase):
    def test_pair_whitening_scales_only_from_selected_training_pairs(self):
        dataset = unittest.mock.Mock()
        dataset.image_path.side_effect = lambda index, role: (index, role)
        dataset.cached_features = {
            (0, "anchor"): torch.tensor([3., 0.]),
            (1, "anchor"): torch.tensor([0., 1.]),
            (2, "anchor"): torch.tensor([100., 200.]),
            **{(i, "positive"): torch.zeros(2) for i in range(3)},
        }
        head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        ridge = whiten_training_pairs(torch, head, dataset, [0, 1])
        self.assertAlmostEqual(ridge, 0.25)
        torch.testing.assert_close(head.weight, torch.diag(torch.tensor([4.75, 0.75]).rsqrt()))
        dataset.cached_features[0, "anchor"] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, "variation"):
            whiten_training_pairs(torch, head, dataset, [0])

    @patch("sys.stderr")
    def test_frozen_vit_requires_its_own_cache_and_destination(self, stderr):
        args = ["train", "--model", "vit-b16-scratch", "--vit-head-from", "source.pt"]
        for extra in (
            ["--output", "result.pt"],
            ["--feature-cache", "features.db"],
            ["--feature-cache", "features.db", "--output", "source.pt"],
            ["--feature-cache", "source.pt", "--output", "result.pt"],
            ["--feature-cache", "features.db", "--output", "result.pt", "--pooling", "cls"],
        ):
            with self.subTest(extra=extra), patch("sys.argv", args + extra), self.assertRaises(SystemExit):
                parse_args()
        with patch("sys.argv", args + [
            "--feature-cache", "features.db", "--output", "result.pt", "--center-features"
        ]):
            self.assertTrue(parse_args().center_features)

    def test_training_defaults_to_triplet_loss(self):
        with patch("sys.argv", ["train"]):
            self.assertEqual(parse_args().loss, "triplet")

    def test_batch_softmax_temperature(self):
        argv = ["train", "--loss", "batch-softmax"]
        with patch("sys.argv", argv):
            self.assertEqual(parse_args().temperature, 0.1)
        with patch("sys.argv", argv + ["--temperature", "0.05"]):
            self.assertEqual(parse_args().temperature, 0.05)

    @patch("sys.stderr")
    def test_temperature_requires_softmax_and_a_positive_finite_value(self, stderr):
        for value in ("0", "-1", "nan", "inf"):
            argv = ["train", "--loss", "batch-softmax", "--temperature", value]
            with self.subTest(value=value), patch("sys.argv", argv), self.assertRaises(SystemExit):
                parse_args()
        with patch("sys.argv", ["train", "--temperature", "0.1"]), self.assertRaises(SystemExit):
            parse_args()

    def test_single_triplet_softmax_rewards_ranking_the_positive_first(self):
        batch = {
            "anchor_group_id": ["a"],
            "positive_group_id": ["a"],
            "negative_group_id": ["b"],
            "source_category_id": [1],
        }
        anchor = torch.tensor([[1., 0.]])
        other = torch.tensor([[0., 1.]])
        correct = batch_softmax_loss(torch, torch.nn.functional, anchor, anchor, other, batch)
        wrong = batch_softmax_loss(torch, torch.nn.functional, anchor, other, anchor, batch)
        self.assertTrue(torch.isfinite(correct))
        self.assertLess(correct.item(), wrong.item())

    def test_batch_softmax_masks_other_categories_and_repeated_garments(self):
        batch = {
            "anchor_group_id": ["a", "a", "c"],
            "positive_group_id": ["a", "a", "c"],
            "negative_group_id": ["x", "y", "z"],
            "source_category_id": [1, 1, 2],
        }
        anchor = torch.tensor([[1., 0.]] * 3)
        positive = torch.tensor([[1., 0.]] * 3, requires_grad=True)
        negative = torch.tensor([[0., 1.], [0.5, 0.866], [1., 0.]], requires_grad=True)
        loss = batch_softmax_loss(
            torch, torch.nn.functional, anchor, positive, negative, batch, temperature=1.
        )
        # First two queries each have two alternatives. The third has just its own.
        expected = torch.logsumexp(torch.tensor([0., -1., -0.5]), dim=0)
        torch.testing.assert_close(loss, (2 * expected + torch.log(torch.tensor(2.))) / 3)
        loss.backward()
        self.assertTrue((positive.grad[:, 0] < 0).all())
        self.assertTrue((negative.grad[:, 0] > 0).all())

    def test_batch_softmax_uses_other_pairs_as_negatives(self):
        batch = {
            "anchor_group_id": ["a", "b"],
            "positive_group_id": ["a", "b"],
            "negative_group_id": ["x", "a"],
            "source_category_id": [1, 1],
        }
        anchor = torch.tensor([[1., 0.], [0., 1.]])
        positive = anchor.clone().requires_grad_()
        negative = -anchor
        loss = batch_softmax_loss(torch, torch.nn.functional, anchor, positive, negative, batch)
        loss.backward()
        self.assertGreater(positive.grad[1, 0].item(), 0)

    @patch("sys.stderr")
    def test_batch_softmax_rejects_single_negative_mining(self, stderr):
        argv = ["train", "--loss", "batch-softmax", "--negative-mining", "in-batch"]
        with patch("sys.argv", argv), self.assertRaises(SystemExit) as error:
            parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_vit_initialization_defaults_to_the_data_seed(self):
        with patch("sys.argv", ["train", "--model", "vit-b16-scratch", "--seed", "7"]):
            args = parse_args()
        self.assertEqual(args.init_seed, 7)

    def test_vit_initialization_can_change_independently_of_sampling(self):
        argv = ["train", "--model", "vit-b16-scratch", "--seed", "7", "--init-seed", "0"]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.init_seed, 0)

    @patch("sys.stderr")
    def test_pretrained_clip_rejects_initialization_seed(self, stderr):
        with patch("sys.argv", ["train", "--init-seed", "43"]):
            with self.assertRaises(SystemExit) as error:
                parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_category_batches_preserve_examples_and_shuffle_reproducibly(self):
        categories = [1] * 9 + [2] * 5 + [3] * 2
        sampler = CategoryBatchSampler(categories, batch_size=4, seed=42)
        replica = CategoryBatchSampler(categories, batch_size=4, seed=42)

        first = list(sampler)
        self.assertEqual(first, list(replica))
        self.assertEqual(len(first), len(sampler))
        self.assertEqual(sorted(index for batch in first for index in batch), list(range(16)))
        same_category_batches = sum(
            len({categories[index] for index in batch}) == 1 for batch in first
        )
        self.assertEqual(same_category_batches, 3)

        second = list(sampler)
        self.assertEqual(second, list(replica))
        self.assertNotEqual(second, first)

    def test_category_batches_keep_leftover_examples(self):
        sampler = CategoryBatchSampler([1, 1, 1, 2, 2], batch_size=4, seed=42)
        self.assertEqual(sorted(map(len, sampler)), [1, 4])

    def test_subset_is_limited_and_repeatable(self):
        first = choose_subset_indexes(length=100, limit=10, seed=7)
        second = choose_subset_indexes(length=100, limit=10, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertEqual(first, sorted(first))

    def test_subset_uses_every_item_when_limit_is_larger(self):
        self.assertEqual(
            choose_subset_indexes(length=3, limit=10, seed=7),
            [0, 1, 2]
        )

    def test_collate_keeps_roles_and_ids_together(self):
        samples = [
            {
                "anchor": "anchor-a",
                "positive": "positive-a",
                "negative": "negative-a",
                "anchor_id": "a",
                "positive_id": "p-a",
                "negative_id": "n-a"
            },
            {
                "anchor": "anchor-b",
                "positive": "positive-b",
                "negative": "negative-b",
                "anchor_id": "b",
                "positive_id": "p-b",
                "negative_id": "n-b"
            }
        ]

        batch = collate_triplets(samples)

        self.assertEqual(batch["anchor"], ["anchor-a", "anchor-b"])
        self.assertEqual(batch["positive_id"], ["p-a", "p-b"])
        self.assertEqual(batch["negative_id"], ["n-a", "n-b"])

    def test_mining_skips_the_same_garment_and_other_categories(self):
        anchor = torch.tensor([[1., 0.], [0., 1.], [0., -1.]])
        positive = torch.tensor([[1., 0.], [0.8, 0.6], [1., 0.]], requires_grad=True)
        negative = torch.tensor([[0., 1.], [1., 0.], [0., -1.]])
        batch = {
            "anchor_group_id": ["a", "b", "c"],
            "positive_group_id": ["a", "b", "c"],
            "negative_group_id": ["x", "a", "y"],
            "source_category_id": [1, 1, 2],
        }

        chosen, replaced = choose_in_batch_negatives(torch, anchor, positive, negative, batch)

        torch.testing.assert_close(chosen[0], positive[1])
        torch.testing.assert_close(chosen[2], negative[2])
        self.assertEqual(replaced, 2)
        chosen[0].sum().backward()
        torch.testing.assert_close(positive.grad[1], torch.ones(2))

    def test_mining_rejects_a_negative_labeled_as_the_same_garment(self):
        triplet = {
            role: {"item_group_id": "same-garment", "source_category_id": 1}
            for role in ("anchor", "positive", "negative")
        }
        triplet["source_category_id"] = 1

        with self.assertRaisesRegex(ValueError, "inconsistent garment group IDs"):
            validate_mining_labels([triplet], [0])

    def test_semi_hard_mining_prefers_the_closest_farther_valid_garment(self):
        anchor = torch.tensor([[1., 0.]] * 3)
        positive = torch.tensor([[0.8, 0.6], [0.75, 0.6614378], [0.79, 0.6131068]])
        negative = torch.tensor([[0.95, 0.3122499], [0.78, 0.6257795], [0.9, 0.4358899]])
        batch = {
            "anchor_group_id": ["a", "b", "c"],
            "positive_group_id": ["a", "b", "c"],
            "negative_group_id": ["x", "a", "y"],
            "source_category_id": [1, 1, 2],
        }

        chosen, _ = choose_in_batch_negatives(
            torch, anchor, positive, negative, batch, semi_hard=True
        )

        # The closest overall crop is hard. The same garment and other
        # category have slightly farther crops but remain ineligible.
        torch.testing.assert_close(chosen[0], positive[1])
        torch.testing.assert_close(chosen[2], negative[2])

    def test_semi_hard_mining_falls_back_to_the_least_hard_or_nearest_easy_crop(self):
        anchor = torch.tensor([[1., 0.]] * 2)
        batch = {
            "anchor_group_id": ["a", "b"],
            "positive_group_id": ["a", "b"],
            "negative_group_id": ["x", "y"],
            "source_category_id": [1, 1],
        }
        for positive_similarities, negative_similarities in (
            ([0.5, 0.8], [0.9, 0.7]),  # All negatives are hard for anchor a.
            ([0.8, 0.1], [0.2, 0.4]),  # All negatives are easy for anchor a.
        ):
            with self.subTest(positive=positive_similarities[0]):
                positive = torch.tensor([[score, (1 - score ** 2) ** 0.5]
                                         for score in positive_similarities])
                negative = torch.tensor([[score, (1 - score ** 2) ** 0.5]
                                         for score in negative_similarities])
                chosen, _ = choose_in_batch_negatives(
                    torch, anchor, positive, negative, batch, semi_hard=True
                )
                torch.testing.assert_close(chosen[0], negative[1])


if __name__ == "__main__":
    unittest.main()

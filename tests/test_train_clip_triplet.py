import unittest

import torch

from scripts.train_clip_triplet import (
    choose_in_batch_negatives,
    choose_subset_indexes,
    collate_triplets,
    validate_mining_labels,
)


class TrainClipTripletTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

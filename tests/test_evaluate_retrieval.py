import unittest

import numpy as np

from scripts.evaluate_retrieval import calculate_recall


class RetrievalTests(unittest.TestCase):
    def test_filtering_out_every_match_counts_as_a_miss(self):
        gallery = [
            {"pair_id": 7, "style": 1, "category_id": 3},
            {"pair_id": 7, "style": 2, "category_id": 4},
        ]
        queries = [
            {"pair_id": 7, "style": 1, "cls": 3},  # correct match remains
            {"pair_id": 7, "style": 1, "cls": 4},  # wrong style remains
            {"pair_id": 7, "style": 1, "cls": 5},  # no candidates remain
            {"pair_id": 8, "style": 1, "cls": 3},  # no match in the original gallery
        ]
        vectors = np.array([[1., 0.]] * len(queries))
        recall, hits, results = calculate_recall(
            queries, vectors, gallery, np.eye(2), category_filter=True
        )
        self.assertEqual(hits, {1: 1, 5: 1, 10: 1})
        self.assertEqual(recall, {1: 1/3, 5: 1/3, 10: 1/3})
        self.assertEqual([q["first_correct_rank"] for q in results], [1, None, None])
        self.assertFalse(results[1]["top_results"][0]["is_correct"])
        self.assertEqual(results[2]["top_results"], [])

        full_recall, _, full_results = calculate_recall(queries, vectors, gallery, np.eye(2))
        self.assertEqual(len(full_results), len(results))
        self.assertEqual(full_recall[5], 1.0)

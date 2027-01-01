import unittest

import numpy as np

from scripts.evaluate_retrieval import calculate_recall, gallery_penalties


class RetrievalTests(unittest.TestCase):
    def test_gallery_calibration_uses_nearest_training_vectors_across_batches(self):
        users = np.array([[1., 0.]] * 20 + [[0., 1.]], dtype=np.float32)
        gallery = np.array([[1., 0.]] * 128 + [[0., 1.]], dtype=np.float32)
        penalties = gallery_penalties(gallery, users)
        np.testing.assert_allclose(penalties[:128], 0.5)
        self.assertAlmostEqual(penalties[128], 0.025)
        for bad in (users[:19], users * 2, users[:, :1]):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                gallery_penalties(gallery, bad)

    def test_penalty_changes_ranking_while_preserving_cosine_and_query_count(self):
        queries = [{"pair_id": 1, "style": 1}]
        gallery = [{"pair_id": i, "style": 1} for i in range(2, 7)] + queries
        q = np.array([[1., 0.]])
        g = np.array([[1., 0.]] * 5 + [[0.8, 0.6]])
        baseline, _, _ = calculate_recall(queries, q, gallery, g)
        calibrated, _, rows = calculate_recall(
            queries, q, gallery, g, penalties=np.array([0.4] * 5 + [0.1])
        )
        self.assertEqual(baseline[5], 0.)
        self.assertEqual(calibrated[5], 1.)
        top = rows[0]["top_results"][0]
        self.assertAlmostEqual(top["similarity_score"], 0.7)
        self.assertAlmostEqual(top["cosine_similarity"], 0.8)
        with self.assertRaisesRegex(ValueError, "per gallery"):
            calculate_recall(queries, q, gallery, g, penalties=np.zeros(1))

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

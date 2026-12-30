import unittest

from scripts.compare_scratch_recall import recount
from src.config import VIT_MODEL_NAME


class ScratchRecallTests(unittest.TestCase):
    def setUp(self):
        self.query = {"query_image_id": 5, "bbox": [1, 1, 4, 4], "pair_id": 7, "style": 5}
        self.gallery = [
            {"gallery_image_id": i, "bbox": [1, 1, 5, 5], "pair_id": 7, "style": i}
            for i in range(1, 11)
        ]
        self.report = {
            "model": VIT_MODEL_NAME, "embedding_size": 256, "category_filter": False,
            "skipped_queries": 0, "skipped_gallery_items": 0, "query_count": 1,
            "gallery_count": 10, "queries": [dict(self.query, top_results=self.gallery.copy())],
            "recall_at_1": 0., "recall_at_5": 1., "recall_at_10": 1.,
        }

    def test_recomputes_identity_at_the_fifth_position(self):
        hits = recount(self.report, [self.query], self.gallery)
        self.assertEqual(hits, {1: set(), 5: {0}, 10: {0}})
        with self.assertRaisesRegex(ValueError, "Recall@5"):
            recount(dict(self.report, recall_at_5=0.), [self.query], self.gallery)

    def test_rejects_filtered_models_mismatched_queries_and_duplicate_crops(self):
        for field, value in (("category_filter", True), ("model", "clip"), ("embedding_size", 512)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                recount(dict(self.report, **{field: value}), [self.query], self.gallery)
        with self.assertRaisesRegex(ValueError, "Query"):
            recount(self.report, [dict(self.query, query_image_id=6)], self.gallery)
        self.report["queries"][0]["top_results"][0] = self.gallery[1]
        with self.assertRaisesRegex(ValueError, "distinct"):
            recount(self.report, [self.query], self.gallery)

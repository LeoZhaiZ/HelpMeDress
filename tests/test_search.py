import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient, models

from src.search import VectorSearchService


class CatalogRankingTests(unittest.TestCase):
    def test_local_index_survives_reopening_for_the_api(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, {"HELPMEDRESS_QDRANT_PATH": folder}
        ):
            writer = VectorSearchService("demo", reference_users=self.users)
            try:
                writer.create_collection_if_needed(2)
                writer.upsert_item({"id": 7}, [1., 0.])
            finally:
                writer.client.close()
            reader = VectorSearchService("demo", reference_users=self.users)
            try:
                self.assertEqual(reader.count_points(), 1)
                self.assertAlmostEqual(reader.search_similar([1., 0.])[0]["similarity_score"], 0.5)
            finally:
                reader.client.close()

    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.users = np.array([[1., 0.]] * 20, dtype=np.float32)

    def test_calibration_changes_winner_before_top_k_and_preserves_filters(self):
        service = VectorSearchService("scratch", client=self.client, reference_users=self.users)
        service.create_collection_if_needed(2)
        service.create_collection_if_needed(2)
        # Raw cosine favors the generic shirt 0.8 to 0.6. Only the shirt
        # receives a 0.5 penalty, so the dress should win even at limit one.
        shirt = {"id": "shop-shirt", "category": "top"}
        service.upsert_item(shirt, [1., 0.])
        points = [models.PointStruct(
            id=9, vector=[0., 1.], payload={"id": "dress", "category": "dress"}
        )]
        service.upsert_points(points)
        service.upsert_points(points)
        self.assertEqual(points[0].vector, [0., 1.])
        self.assertEqual(service.count_points(), 2)
        query = [0.8, 0.6]
        first = service.search_similar(query, top_k=1)
        self.assertEqual(first[0]["id"], "dress")
        self.assertAlmostEqual(first[0]["similarity_score"], 0.6, places=6)
        top = service.search_similar(query, category="top")
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0]["id"], "shop-shirt")
        self.assertAlmostEqual(top[0]["similarity_score"], 0.3, places=6)
        self.assertEqual(query, [0.8, 0.6])

    def test_cosine_index_remains_compatible_and_rejects_calibrated_reuse(self):
        service = VectorSearchService("plain", client=self.client)
        service.create_collection_if_needed(2)
        service.upsert_item({"id": 5}, [1., 0.])
        self.assertAlmostEqual(service.search_similar([0.8, 0.6])[0]["similarity_score"], 0.8, places=6)
        other = VectorSearchService("plain", client=self.client, reference_users=self.users)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            other.create_collection_if_needed(2)

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.catalog import PROJECT_ROOT, create_catalog_services
from src.config import CLIP_MODEL_NAME, QDRANT_COLLECTION_NAME


@patch("src.catalog.VectorSearchService")
@patch("src.catalog.EmbeddingService")
class CatalogConfigurationTests(unittest.TestCase):
    def test_default_uses_the_existing_pretrained_collection(
        self, embedding_service, search_service
    ):
        with patch.dict(os.environ, {"HELPMEDRESS_CLIP_CHECKPOINT": ""}):
            services = create_catalog_services()

        embedding_service.assert_called_once_with(checkpoint_path=None)
        search_service.assert_called_once_with(
            collection_name=QDRANT_COLLECTION_NAME
        )
        self.assertEqual(
            services,
            (embedding_service.return_value, search_service.return_value)
        )

    def test_collection_follows_the_loaded_weights(
        self, embedding_service, search_service
    ):
        projection = SimpleNamespace(weight=torch.tensor([[1.0, 2.0]]))
        embedding_service.return_value.model_name = CLIP_MODEL_NAME
        embedding_service.return_value.model = SimpleNamespace(
            visual_projection=projection
        )
        first_path = "data/processed/checkpoints/first.pt"

        with patch.dict(os.environ, {"HELPMEDRESS_CLIP_CHECKPOINT": first_path}):
            create_catalog_services()
            first_collection = search_service.call_args.kwargs["collection_name"]

        embedding_service.assert_called_once_with(
            checkpoint_path=PROJECT_ROOT / first_path
        )
        self.assertRegex(
            first_collection, f"^{QDRANT_COLLECTION_NAME}_clip_[0-9a-f]{{24}}$"
        )

        with patch.dict(os.environ, {"HELPMEDRESS_CLIP_CHECKPOINT": "/tmp/copy.pt"}):
            create_catalog_services()
            embedding_service.assert_called_with(checkpoint_path=Path("/tmp/copy.pt"))
            self.assertEqual(
                search_service.call_args.kwargs["collection_name"], first_collection
            )

            projection.weight = torch.tensor([[2.0, 1.0]])
            create_catalog_services()
            self.assertNotEqual(
                search_service.call_args.kwargs["collection_name"], first_collection
            )

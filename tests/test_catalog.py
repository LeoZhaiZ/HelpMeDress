import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.catalog import PROJECT_ROOT, create_catalog_services
from src.config import CLIP_MODEL_NAME, QDRANT_COLLECTION_NAME, VIT_MODEL_NAME


@patch("src.catalog.VectorSearchService")
@patch("src.catalog.EmbeddingService")
class CatalogConfigurationTests(unittest.TestCase):
    def test_vit_collection_tracks_encoder_pooling_and_reference_bank(self, embed, search):
        network = torch.nn.Linear(2, 2)
        network.pooling = "mean-std"
        network.register_buffer("reference_users", torch.eye(2).repeat(10, 1), persistent=False)
        embed.return_value.model = network

        def collection():
            create_catalog_services()
            return search.call_args.kwargs["collection_name"]

        with patch.dict(os.environ, {
            "HELPMEDRESS_VIT_CHECKPOINT": "scratch.pt", "HELPMEDRESS_CLIP_CHECKPOINT": "",
            "HELPMEDRESS_VIT_VIEWS": "1",
        }):
            embed.return_value.three_view = False
            first = collection()
            embed.assert_called_once_with(
                checkpoint_path=PROJECT_ROOT / "scratch.pt", model_name=VIT_MODEL_NAME, three_view=False
            )
            with patch.dict(os.environ, {"HELPMEDRESS_VIT_VIEWS": "3"}):
                embed.return_value.three_view = True
                self.assertNotEqual(collection(), first)
                self.assertTrue(embed.call_args.kwargs["three_view"])
            embed.return_value.three_view = False
            self.assertTrue(first.startswith(QDRANT_COLLECTION_NAME + "_vit_"))
            self.assertEqual(search.call_args.kwargs["reference_users"].shape, (20, 2))
            with patch.dict(os.environ, {"HELPMEDRESS_VIT_CHECKPOINT": "copy.pt"}):
                self.assertEqual(first, collection())
            with torch.no_grad():
                network.weight.add_(1)
            second = collection()
            self.assertNotEqual(first, second)
            network.pooling = "mean"
            third = collection()
            self.assertNotEqual(second, third)
            network.reference_users = None
            self.assertNotEqual(third, collection())

    def test_conflicting_models_fail_before_loading(self, embed, search):
        with patch.dict(os.environ, {
            "HELPMEDRESS_VIT_CHECKPOINT": "scratch.pt", "HELPMEDRESS_CLIP_CHECKPOINT": "clip.pt"
        }), self.assertRaisesRegex(ValueError, "checkpoint"):
            create_catalog_services()
        embed.assert_not_called()
        search.assert_not_called()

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

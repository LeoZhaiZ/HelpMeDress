import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from src.config import CLIP_MODEL_NAME, VIT_MODEL_NAME
from src.embed import EmbeddingService, load_visual_projection_checkpoint
from src.garment_details import DETAIL_WIDTH, garment_details
from src.vit_embedding import ViTB16EmbeddingModel, load_vit_checkpoint, pool_vit_tokens


class EmbedCheckpointTests(unittest.TestCase):
    def test_three_views_use_equal_votes_in_input_order_and_preserve_pixels(self):
        service = EmbeddingService.__new__(EmbeddingService)
        service.model_name = VIT_MODEL_NAME
        service.device = "cpu"
        service.three_view = True
        crops = [Image.new("L", (10, 10)), Image.new("RGB", (1, 1))]
        crops[0].putpixel((0, 0), 255)
        inputs = SimpleNamespace(pixel_values=None)
        inputs.to = lambda device: inputs
        views = []

        def processor(images, return_tensors):
            views.append(images)
            return inputs

        service.processor = processor
        with patch.object(service, "model", create=True, side_effect=[
            torch.tensor([[100., 0.], [0., 1.]]),
            torch.tensor([[0., 1.], [0., 1.]]),
            torch.tensor([[1., 0.], [0., 1.]]),
        ]) as encoder:
            encoder.garment_details = True
            output = torch.tensor(service.embed_images(crops))
        expected_details = garment_details([image.convert("RGB") for image in crops])
        for call in encoder.call_args_list:
            torch.testing.assert_close(call.kwargs["details"], expected_details)
        expected = torch.nn.functional.normalize(torch.tensor([[2., 1.], [0., 3.]]))
        torch.testing.assert_close(output, expected)
        self.assertEqual(views[1][0].getpixel((9, 0)), (255, 255, 255))
        self.assertEqual(views[2][0].size, (8, 8))
        self.assertEqual(views[2][1].size, (1, 1))
        self.assertEqual(crops[0].getpixel((0, 0)), 255)

    def test_three_view_rejects_clip_before_loading_weights(self):
        with self.assertRaisesRegex(ValueError, "ViT"):
            EmbeddingService(three_view=True)

    @patch("src.vit_embedding.ViTModel", return_value=torch.nn.Identity())
    def test_detail_checkpoint_uses_the_original_crop_and_keeps_256_outputs(self, encoder):
        model = ViTB16EmbeddingModel(pooling="mean-std", garment_details=True)
        model.visual_projection.center = torch.zeros(1536 + DETAIL_WIDTH)
        path = self.root / "details.pt"
        torch.save({
            "model_name": VIT_MODEL_NAME, "pooling": model.pooling,
            "garment_details": True, "model_state_dict": model.state_dict(),
        }, path)
        restored, _ = load_vit_checkpoint(path)
        images = [Image.new("RGB", (4, 8), "red"), Image.new("RGB", (8, 4), "red")]
        details = garment_details(images)
        self.assertEqual(details.shape, (2, DETAIL_WIDTH))
        self.assertFalse(torch.equal(details[0], details[1]))
        states = torch.randn(2, 3, 768)
        tokens = pool_vit_tokens(states, restored.pooling)
        expected = model.visual_projection(torch.cat((tokens, details), dim=1))
        with patch.object(restored.vision_model, "forward", return_value=SimpleNamespace(last_hidden_state=states)):
            output = restored(torch.zeros(2, 3, 224, 224), details=details)
            self.assertEqual(output.shape, (2, 256))
            torch.testing.assert_close(output, expected)
            with self.assertRaisesRegex(ValueError, "details"):
                restored(torch.zeros(2, 3, 224, 224))

    @patch("src.vit_embedding.ViTModel", return_value=torch.nn.Identity())
    def test_vit_reference_users_are_available_for_ranking_and_excluded_from_metadata(self, encoder):
        model = ViTB16EmbeddingModel()
        path = self.root / "references.pt"
        state = {
            "model_name": VIT_MODEL_NAME,
            "model_state_dict": model.state_dict(),
            "reference_user_count": 20,
            "reference_users": torch.eye(20, 256),
        }
        torch.save(state, path)
        restored, metadata = load_vit_checkpoint(path)
        torch.testing.assert_close(restored.reference_users, state["reference_users"])
        self.assertNotIn("reference_users", metadata)
        self.assertNotIn("reference_users", restored.state_dict())
        torch.save(dict(state, reference_users=torch.ones(20, 8)), path)
        with self.assertRaisesRegex(ValueError, "reference"):
            load_vit_checkpoint(path)

    @patch("src.vit_embedding.ViTModel")
    def test_centered_vit_projection_matches_cached_and_image_paths_after_reload(self, backbone):
        model = ViTB16EmbeddingModel(pooling="mean")
        projection = model.visual_projection
        projection.center = torch.randn(projection.in_features)
        patches = torch.randn(2, 3, projection.in_features)
        backbone.return_value.return_value = SimpleNamespace(last_hidden_state=patches)
        path = self.root / "centered.pt"
        torch.save({
            "model_name": VIT_MODEL_NAME,
            "pooling": "mean",
            "model_state_dict": model.state_dict(),
        }, path)
        restored, _ = load_vit_checkpoint(path)
        cached = patches[:, 1:].mean(dim=1)
        expected = (cached - projection.center) @ projection.weight.T
        torch.testing.assert_close(restored(patches), expected)
        torch.testing.assert_close(restored.visual_projection(cached), expected)

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_loads_projection_weights_and_returns_metrics(self):
        model = SimpleNamespace(
            visual_projection=torch.nn.Linear(3, 2, bias=False)
        )
        expected_weight = torch.tensor([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]
        ])
        checkpoint_path = self.root / "checkpoint.pt"
        torch.save({
            "model_name": CLIP_MODEL_NAME,
            "visual_projection_state_dict": {
                "weight": expected_weight
            },
            "projection_weight_change": 0.25
        }, checkpoint_path)

        metadata = load_visual_projection_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path
        )

        self.assertTrue(torch.equal(
            model.visual_projection.weight,
            expected_weight
        ))
        self.assertEqual(metadata["projection_weight_change"], 0.25)
        self.assertNotIn("visual_projection_state_dict", metadata)

    def test_rejects_checkpoint_for_a_different_model(self):
        model = SimpleNamespace(
            visual_projection=torch.nn.Linear(3, 2, bias=False)
        )
        checkpoint_path = self.root / "wrong-model.pt"
        torch.save({
            "model_name": "some-other-model",
            "visual_projection_state_dict": model.visual_projection.state_dict()
        }, checkpoint_path)

        with self.assertRaisesRegex(ValueError, "does not match"):
            load_visual_projection_checkpoint(model, checkpoint_path)

    def test_rejects_projection_with_the_wrong_shape(self):
        model = SimpleNamespace(
            visual_projection=torch.nn.Linear(3, 2, bias=False)
        )
        checkpoint_path = self.root / "wrong-shape.pt"
        torch.save({
            "model_name": CLIP_MODEL_NAME,
            "visual_projection_state_dict": {
                "weight": torch.ones(4, 4)
            }
        }, checkpoint_path)

        with self.assertRaisesRegex(ValueError, "do not match"):
            load_visual_projection_checkpoint(model, checkpoint_path)

    @patch("src.vit_embedding.ViTModel", side_effect=lambda *args, **kwargs: torch.nn.Identity())
    @patch("src.vit_embedding.make_vit_image_processor")
    def test_vit_loads_legacy_and_explicit_embedding_sizes(self, processor, backbone):
        for width in (256, 512):
            with self.subTest(width=width):
                model = ViTB16EmbeddingModel(embedding_size=width)
                state = {"model_name": VIT_MODEL_NAME, "model_state_dict": model.state_dict()}
                if width == 512:
                    state["embedding_size"] = width
                path = self.root / f"vit_{width}.pt"
                torch.save(state, path)

                service = EmbeddingService(path, model_name=VIT_MODEL_NAME)
                self.assertEqual(service.get_embedding_size(), width)
                self.assertEqual(service.model.pooling, "cls")
                torch.testing.assert_close(
                    service.model.visual_projection.weight.cpu(), model.visual_projection.weight
                )

    @patch("src.vit_embedding.ViTModel")
    def test_vit_mean_pooling_excludes_the_summary_token(self, backbone):
        hidden = torch.tensor([
            [[100., 200.], [1., 2.], [5., 8.]],
            [[300., 400.], [3., 6.], [7., 10.]],
        ])
        backbone.return_value.return_value = SimpleNamespace(last_hidden_state=hidden)
        for pooling, expected in (
            ("cls", hidden[:, 0]),
            ("mean", torch.tensor([[3., 5.], [5., 8.]])),
            ("mean-std", torch.tensor([[3., 5., 2., 3.], [5., 8., 2., 2.]])),
        ):
            with self.subTest(pooling=pooling):
                model = ViTB16EmbeddingModel(pooling=pooling)
                model.visual_projection = torch.nn.Identity()
                torch.testing.assert_close(model(pixel_values=hidden), expected)

    @patch("src.vit_embedding.ViTModel")
    def test_patch_statistics_preserve_256_outputs_and_reload(self, backbone):
        model = ViTB16EmbeddingModel(pooling="mean-std")
        self.assertEqual(model.visual_projection.in_features, 1536)
        model.visual_projection.center = torch.randn(1536)
        # Identical patches have zero spread. Gradients must stay finite.
        tokens = torch.ones(2, 4, 768, requires_grad=True)
        backbone.return_value.return_value = SimpleNamespace(last_hidden_state=tokens)
        output = model(tokens)
        self.assertEqual(output.shape, (2, 256))
        output.sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        path = self.root / "patch_stats.pt"
        torch.save({
            "model_name": VIT_MODEL_NAME, "pooling": "mean-std",
            "model_state_dict": model.state_dict(),
        }, path)
        restored, _ = load_vit_checkpoint(path)
        torch.testing.assert_close(restored(tokens), output)

    @patch("src.vit_embedding.ViTModel", return_value=torch.nn.Identity())
    def test_vit_restores_checkpoint_pooling_and_rejects_unknown_modes(self, backbone):
        model = ViTB16EmbeddingModel(pooling="mean")
        state = {
            "model_name": VIT_MODEL_NAME,
            "pooling": "mean",
            "model_state_dict": model.state_dict(),
        }
        path = self.root / "vit_mean.pt"
        torch.save(state, path)
        restored, _ = load_vit_checkpoint(path)
        self.assertEqual(restored.pooling, "mean")

        state["pooling"] = "unknown"
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "Unsupported ViT-B/16 pooling"):
            load_vit_checkpoint(path)

    @patch("src.vit_embedding.ViTModel", return_value=torch.nn.Identity())
    def test_vit_rejects_width_that_disagrees_with_projection_weights(self, backbone):
        path = self.root / "width_mismatch.pt"
        torch.save({
            "model_name": VIT_MODEL_NAME,
            "embedding_size": 512,
            "model_state_dict": ViTB16EmbeddingModel(embedding_size=256).state_dict()
        }, path)
        with self.assertRaisesRegex(ValueError, "weights do not match"):
            load_vit_checkpoint(path)


if __name__ == "__main__":
    unittest.main()

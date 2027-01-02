import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from scripts.train_clip_triplet import encode_triplet_batch
from src.garment_details import garment_details
from src.vision_cache import load_vision_features


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(3))
        self.config = SimpleNamespace(hidden_size=3, to_dict=lambda: {"width": 3})
        self.calls = 0

    def forward(self, pixel_values):
        self.calls += 1
        return SimpleNamespace(pooler_output=pixel_values * self.scale)


class PixelProcessor:
    def to_dict(self):
        return {"mode": "RGB"}

    def __call__(self, images, return_tensors):
        pixels = [image.getpixel((0, 0)) for image in images]
        return SimpleNamespace(pixel_values=torch.tensor(pixels, dtype=torch.float32))


class VisionCacheTests(unittest.TestCase):
    def test_crop_details_reuse_and_preserve_cached_tokens(self):
        encoder = TinyEncoder()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "red.png"
            photo = Image.new("RGB", (7, 18), (255, 0, 0))
            photo.save(path)

            def load(details):
                return load_vision_features(
                    [path], path.with_suffix(".db"), encoder, PixelProcessor(),
                    torch.device("cpu"), batch_size=1, include_details=details
                )[path]

            original = load(False)
            expected = torch.cat((original, garment_details([photo])[0]))
            torch.testing.assert_close(load(True), expected)
            torch.testing.assert_close(load(False), original)
            self.assertEqual(encoder.calls, 1)

    def test_scratch_pooling_modes_use_distinct_cache_entries(self):
        encoder = TinyEncoder()
        processor = PixelProcessor()
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "shirt.png"
            Image.new("RGB", (2, 2), (1, 2, 3)).save(image)
            def load(pooling):
                return load_vision_features(
                    [image], Path(folder) / "features.sqlite3", encoder, processor,
                    torch.device("cpu"), batch_size=1, vit_pooling=pooling
                )[image]

            tokens = torch.tensor([[[9., 8., 7.], [1., 2., 3.], [3., 4., 5.]]])
            with patch.object(encoder, "forward", return_value=SimpleNamespace(last_hidden_state=tokens)) as encode:
                torch.testing.assert_close(load("mean"), torch.tensor([2., 3., 4.]))
                torch.testing.assert_close(load("cls"), tokens[0, 0])
                torch.testing.assert_close(load("mean"), torch.tensor([2., 3., 4.]))
                expected = torch.tensor([2., 3., 4., 1., 1., 1.])
                torch.testing.assert_close(load("mean-std"), expected)
                torch.testing.assert_close(load("mean-std"), expected)
                self.assertEqual(encode.call_count, 3)

    def test_retries_a_read_that_changes_the_image_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.png"
            Image.new("RGB", (2, 2), (10, 20, 30)).save(image)
            original_mtime = image.stat().st_mtime_ns
            original_open = Image.open
            encoder = TinyEncoder()

            def load():
                return load_vision_features(
                    [image], root / "features.sqlite3", encoder, PixelProcessor(),
                    torch.device("cpu"), batch_size=2
                )[image]

            def open_while_materializing(path):
                if image.stat().st_mtime_ns == original_mtime:
                    Image.new("RGB", (2, 2), (30, 20, 10)).save(path)
                    os.utime(path, ns=(original_mtime, original_mtime + 1_000_000_000))
                return original_open(path)

            with patch("src.vision_cache.Image.open", side_effect=open_while_materializing) as opened:
                feature = load()
                self.assertEqual(opened.call_count, 2)

            torch.testing.assert_close(feature, torch.tensor([30., 20., 10.]))
            torch.testing.assert_close(load(), feature)
            self.assertEqual(encoder.calls, 1)

    def test_reuses_features_and_invalidates_changed_images_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.png"
            Image.new("RGB", (2, 2), (10, 20, 30)).save(image)
            encoder = TinyEncoder()

            def load():
                return load_vision_features(
                    [image, image], root / "features.sqlite3", encoder,
                    PixelProcessor(), torch.device("cpu"), batch_size=2
                )[image]

            first = load()
            torch.testing.assert_close(load(), first)
            self.assertEqual(encoder.calls, 1)
            self.assertFalse(first.requires_grad)

            original_mtime = image.stat().st_mtime_ns
            Image.new("RGB", (2, 2), (30, 20, 10)).save(image)
            os.utime(image, ns=(original_mtime, original_mtime + 1_000_000_000))
            changed_image = load()
            self.assertEqual(encoder.calls, 2)
            torch.testing.assert_close(changed_image, torch.tensor([30., 20., 10.]))

            with torch.no_grad():
                encoder.scale.mul_(2)
            torch.testing.assert_close(load(), changed_image * 2)
            self.assertEqual(encoder.calls, 3)

    def test_projection_can_backpropagate_from_cached_features(self):
        projection = torch.nn.Linear(3, 2, bias=False)
        model = SimpleNamespace(visual_projection=projection)
        batch = {
            "anchor": [torch.tensor([1., 0., 0.])],
            "positive": [torch.tensor([0., 2., 0.])],
            "negative": [torch.tensor([0., 0., 3.])]
        }
        embeddings = encode_triplet_batch(
            torch, torch.nn.functional, model, None, batch, torch.device("cpu")
        )
        loss = sum(embedding.sum() for embedding in embeddings)
        loss.backward()
        self.assertGreater(projection.weight.grad.abs().sum().item(), 0)

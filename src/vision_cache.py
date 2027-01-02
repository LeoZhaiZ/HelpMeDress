"""Persist pooled vision features for training a projection on frozen weights."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import PIL
import torch
from PIL import Image


def encoder_cache_key(vision_model, processor, device, *, vit_pooling=None) -> str:
    """Identify the encoder and preprocessing independently of the projection."""
    settings = {
        "encoder": type(vision_model).__qualname__,
        "config": vision_model.config.to_dict(),
        "processor": type(processor).__qualname__,
        "preprocessing": processor.to_dict(),
        "pytorch": torch.__version__,
        "pillow": PIL.__version__,
        "device": str(device),
    }
    if vit_pooling is not None:
        settings["vit_pooling"] = vit_pooling
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name, weight in vision_model.state_dict().items():
        tensor = weight.detach().cpu().contiguous()
        digest.update(str((name, tensor.shape, tensor.dtype)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def image_version(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def read_stable_image(path: Path) -> tuple[Image.Image, tuple[int, int]]:
    """Read pixels from a stable file version, including after cloud downloads."""
    for _ in range(3):
        version = image_version(path)
        with Image.open(path) as source:
            image = source.convert("RGB")
        if image_version(path) == version:
            return image, version

    raise RuntimeError(f"Image kept changing while reading: {path}")


def load_vision_features(
    image_paths, cache_path: Path, vision_model, processor, device, batch_size: int,
    *, vit_pooling=None, include_details=False
) -> dict[Path, torch.Tensor]:
    """Read current features and encode only missing or changed source images."""
    width = vision_model.config.hidden_size
    if vit_pooling is not None:
        from src.vit_embedding import pool_vit_tokens, pooled_width

        width = pooled_width(width, vit_pooling)
    encoder = encoder_cache_key(vision_model, processor, device, vit_pooling=vit_pooling)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    features = {}
    missing = []
    versions_by_path = {}

    with closing(sqlite3.connect(cache_path, timeout=30)) as database:
        with database:
            database.execute("""
                CREATE TABLE IF NOT EXISTS pooled_features (
                    encoder TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    feature BLOB NOT NULL,
                    PRIMARY KEY (encoder, path)
                )
            """)

        for path in sorted(set(image_paths)):
            version = image_version(path)
            row = database.execute(
                "SELECT feature FROM pooled_features "
                "WHERE encoder = ? AND path = ? AND size = ? AND mtime_ns = ?",
                (encoder, str(path), *version),
            ).fetchone()
            if row is not None and len(row[0]) == width * 4:
                features[path] = torch.frombuffer(bytearray(row[0]), dtype=torch.float32)
                if include_details:
                    versions_by_path[path] = version
            else:
                missing.append(path)

        print(
            f"Frozen feature cache: {len(features)} hits, "
            f"{len(missing)} images to encode.",
            flush=True,
        )
        vision_model.eval()
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            images = []
            versions = []
            for path in batch:
                # Opening a cloud placeholder can update its metadata. Use
                # the version from the actual read, rather than the scan.
                image, version = read_stable_image(path)
                images.append(image)
                versions.append(version)

            # no_grad leaves ordinary tensors that the projection can use in
            # backpropagation later.
            with torch.no_grad():
                pixels = processor(
                    images=images, return_tensors="pt"
                ).pixel_values.to(device)
                output = vision_model(pixel_values=pixels)
                if vit_pooling is None:
                    pooled = output.pooler_output
                else:
                    pooled = pool_vit_tokens(output.last_hidden_state, vit_pooling)
                pooled = pooled.contiguous().cpu().float()
                del output

            rows = []
            for path, version, feature in zip(batch, versions, pooled, strict=True):
                if image_version(path) != version:
                    raise RuntimeError(f"Image changed while encoding: {path}")
                features[path] = feature
                if include_details:
                    versions_by_path[path] = version
                rows.append((encoder, str(path), *version, feature.numpy().tobytes()))

            # Commit each batch so interrupted runs retain their completed work.
            with database:
                database.executemany("""
                    INSERT OR REPLACE INTO pooled_features
                    (encoder, path, size, mtime_ns, feature) VALUES (?, ?, ?, ?, ?)
                """, rows)
            done = start + len(batch)
            if done % (batch_size * 32) == 0 or done == len(missing):
                print(f"Cached frozen features: {done}/{len(missing)}", flush=True)

    if include_details:
        from src.garment_details import garment_details

        # Keep the expensive encoder cache reusable for either projection.
        paths = sorted(features)
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = []
            for path in batch:
                image, version = read_stable_image(path)
                if version != versions_by_path[path]:
                    raise RuntimeError(f"Image changed before extracting garment details: {path}")
                images.append(image)
            for path, details in zip(batch, garment_details(images), strict=True):
                features[path] = torch.cat((features[path], details))
    return features

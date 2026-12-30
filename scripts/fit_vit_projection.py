"""Fit a shared 256D projection using paired user and shop crops of known garments."""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import VIT_MODEL_NAME, VIT_POOLING_MODES


def fit_paired_projection(anchor, positive, width, ridge):
    """Find directions that vary across clothes and agree across views of one item."""
    import torch

    if anchor.shape != positive.shape or anchor.ndim != 2 or len(anchor) < 2:
        raise ValueError("Expected aligned matrices of at least two garment pairs.")
    if not 0 < width <= anchor.shape[1] or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Choose a valid projection width and a positive finite ridge.")
    x, y = anchor.double(), positive.double()
    center = (x.mean(0) + y.mean(0)) / 2
    x, y = x - center, y - center
    scatter = (x.T @ x + y.T @ y) / (2 * len(x))
    agreement = (x.T @ y + y.T @ x) / (2 * len(x))
    if not torch.isfinite(scatter).all() or scatter.trace() <= 0:
        raise ValueError("Expected finite training features with nonzero variation.")

    # Scale by typical feature variance so the ridge is independent of the
    # original feature units. Both directions of a match share one mapping.
    values, axes = torch.linalg.eigh(scatter)
    inverse_scale = (values.clamp_min(0) + ridge * values.mean()).rsqrt()
    whiten = (axes * inverse_scale) @ axes.T
    scores, basis = torch.linalg.eigh(whiten @ agreement @ whiten)
    if scores[-1] <= 0:
        raise ValueError("No positively correlated directions in the training pairs.")
    weights = whiten @ basis[:, -width:] * scores[-width:].clamp_min(0).sqrt()
    return center.float(), weights.T.contiguous().float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--train-triplets", required=True, type=Path)
    parser.add_argument("--feature-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=0.001)
    parser.add_argument(
        "--pooling", choices=VIT_POOLING_MODES, help="Override the checkpoint's token pooling."
    )
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda"), default="cpu",
        help="Device for extracting frozen features. Matrix fitting runs on CPU."
    )
    args = parser.parse_args()
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive.")
    if args.output.exists() or args.output.resolve() == args.feature_cache.resolve():
        parser.error("Choose a fresh output path separate from the cache.")

    import torch
    from scripts.train_clip_triplet import choose_device, validate_mining_labels
    from src.training_data import FashionTripletDataset
    from src.vision_cache import load_vision_features
    from src.vit_embedding import (
        GarmentProjection, load_vit_checkpoint, make_vit_image_processor, pooled_width,
    )

    model, _ = load_vit_checkpoint(args.checkpoint)
    width = model.visual_projection.out_features
    if width != 256:
        parser.error("This scratch ViT benchmark requires 256 outputs.")
    if args.pooling and model.pooling != args.pooling:
        model.pooling = args.pooling
        model.visual_projection = GarmentProjection(
            pooled_width(model.vision_model.config.hidden_size, model.pooling), width
        )
    device = choose_device(torch, args.device)
    training = FashionTripletDataset(args.train_triplets.resolve())
    indexes = list(range(len(training)))
    validate_mining_labels(training.triplets, indexes)
    anchors = [training.image_path(i, "anchor") for i in indexes]
    positives = [training.image_path(i, "positive") for i in indexes]
    features = load_vision_features(
        set(anchors + positives), args.feature_cache, model.vision_model.to(device),
        make_vit_image_processor(), device, batch_size=32, vit_pooling=model.pooling,
    )
    model.cpu()
    center, weight = fit_paired_projection(
        torch.stack([features[path] for path in anchors]),
        torch.stack([features[path] for path in positives]),
        width, args.ridge,
    )
    model.visual_projection.center = center
    with torch.no_grad():
        model.visual_projection.weight.copy_(weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save({
            "model_name": VIT_MODEL_NAME,
            "embedding_size": width,
            "pooling": model.pooling,
            "backbone_source": str(args.checkpoint),
            "train_triplets": str(args.train_triplets),
            "training_pairs": len(training),
            "projection_fit": "symmetric-pair-correlation",
            "ridge": args.ridge,
            "model_state_dict": model.state_dict(),
        }, output)
    print(f"Saved projection from {len(training)} training pairs to {args.output}")


if __name__ == "__main__":
    main()

"""Fit a shared 256D projection using paired user and shop crops of known garments."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import VIT_MODEL_NAME, VIT_POOLING_MODES
from scripts.expand_vit_triplets import is_local


def select_pairs(dataset, held_out):
    """Select matching crops without requiring the unused negative to be downloaded."""
    available = {}
    seen = set()
    indexes = []
    for index, row in enumerate(dataset.triplets):
        identity = row["anchor"]["item_group_id"]
        if identity in held_out:
            raise ValueError("Training and tuning share a garment identity.")
        pair = dataset.image_path(index, "anchor"), dataset.image_path(index, "positive")
        if pair in seen:
            continue
        seen.add(pair)
        for path in pair:
            if path not in available:
                available[path] = is_local(path)
        if not all(available[path] for path in pair):
            continue
        indexes.append(index)
    return indexes


def collect_views(metadata, training, held_out):
    """Group distinct, local user and shop photos by training garment."""
    eligible = {row["anchor"]["item_group_id"] for row in training}
    if eligible & held_out:
        raise ValueError("Training and tuning share a garment identity.")
    groups = defaultdict(lambda: {"user": set(), "shop": set()})
    for item in metadata:
        identity = item.get("item_group_id")
        domain = item.get("source_domain")
        if identity not in eligible or domain not in ("user", "shop"):
            continue
        if item.get("split") != "train":
            raise ValueError("Expected only training images for an eligible garment.")
        path = ROOT / item["image_path"]
        if is_local(path):
            groups[identity][domain].add(path)
    matches = [
        (sorted(group["user"]), sorted(group["shop"]))
        for _, group in sorted(groups.items()) if group["user"] and group["shop"]
    ]
    if len(matches) < 2:
        raise ValueError("Need at least two training garments with both user and shop views.")
    return matches


def fit_multiview_projection(groups, features, width, ridge, *, balance=False, agreement_power=0.5):
    """Compute the moments of all cross-view pairs without stacking duplicate images."""
    import torch

    counts = torch.tensor([(len(user), len(shop)) for user, shop in groups], dtype=torch.double)
    mass = torch.ones(len(groups), dtype=torch.double) if balance else counts.prod(dim=1)
    mass /= mass.sum()
    views = []
    for domain in (0, 1):
        paths = [path for group in groups for path in group[domain]]
        x = torch.stack([features[p] for p in paths]).double()
        sizes = counts[:, domain]
        index = torch.arange(len(groups)).repeat_interleave(sizes.long())
        means = x.new_zeros((len(groups), x.size(1))).index_add_(0, index, x) / sizes[:, None]
        views.append((x, means, (mass / sizes)[index, None]))

    # For one garment, averaging x*y^T over every user/shop combination
    # equals the outer product of its two domain means.
    users, shops = (means for _, means, _ in views)
    center = (mass @ (users + shops)) / 2
    scatter = center.new_zeros((len(center), len(center)))
    for x, _, weights in views:
        centered = x - center
        scatter += centered.T @ (weights * centered) / 2
    cross = (users - center).T @ (mass[:, None] * (shops - center))
    return projection_from_moments(
        center, scatter, (cross + cross.T) / 2, width, ridge, agreement_power
    )


def fit_paired_projection(anchor, positive, width, ridge, *, agreement_power=0.5):
    """Find directions that vary across clothes and agree across views of one item."""
    import torch

    if anchor.shape != positive.shape or anchor.ndim != 2 or len(anchor) < 2:
        raise ValueError("Expected aligned matrices of at least two garment pairs.")
    x, y = anchor.double(), positive.double()
    center = (x.mean(0) + y.mean(0)) / 2
    x, y = x - center, y - center
    scatter = (x.T @ x + y.T @ y) / (2 * len(x))
    agreement = (x.T @ y + y.T @ x) / (2 * len(x))
    return projection_from_moments(center, scatter, agreement, width, ridge, agreement_power)


def projection_from_moments(center, scatter, agreement, width, ridge, agreement_power=0.5):
    import torch

    if not 0 < width <= len(center) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Choose a valid projection width and a positive finite ridge.")
    if not math.isfinite(agreement_power) or agreement_power <= 0:
        raise ValueError("Agreement power must be finite and positive.")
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
    # A larger exponent discounts directions that agree only weakly between views.
    scale = scores[-width:].clamp_min(0).pow(agreement_power)
    weights = whiten @ basis[:, -width:] * scale
    if not torch.isfinite(weights.float()).all() or not weights.float().any():
        raise ValueError("Agreement power produced unusable projection weights.")
    return center.float(), weights.T.contiguous().float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--train-triplets", required=True, type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--train-metadata", type=Path,
        help="Pair all local user and shop views of each training garment."
    )
    sources.add_argument(
        "--local-pairs-only", action="store_true",
        help="Use unique local user/shop pairs even when the negative crop is offline."
    )
    parser.add_argument(
        "--balance-garments", action="store_true",
        help="Give each garment equal total weight across its matches in --train-metadata."
    )
    parser.add_argument(
        "--tuning-triplets", type=Path,
        default=ROOT / "data/processed/deepfashion2_tuning_triplets.json",
        help="Exclude tuning identities when selecting local pairs."
    )
    parser.add_argument("--feature-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=0.001)
    parser.add_argument(
        "--garment-details", action="store_true",
        help="Fit the projection on ViT tokens plus crop shape, color and texture."
    )
    parser.add_argument(
        "--agreement-power", type=float, default=0.5,
        help="Exponent for positive user/shop agreement scores (default: square root)."
    )
    parser.add_argument(
        "--store-reference-users", action="store_true",
        help="Save unique training user vectors for optional gallery calibration."
    )
    parser.add_argument(
        "--pooling", choices=VIT_POOLING_MODES, help="Override the checkpoint's token pooling."
    )
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda"), default="cpu",
        help="Device for extracting frozen features. Matrix fitting runs on CPU."
    )
    args = parser.parse_args()
    if not math.isfinite(args.agreement_power) or args.agreement_power <= 0:
        parser.error("--agreement-power must be finite and positive.")
    if args.store_reference_users and not args.train_metadata:
        parser.error("--store-reference-users requires --train-metadata.")
    if args.balance_garments and not args.train_metadata:
        parser.error("--balance-garments requires --train-metadata.")
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive.")
    if args.output.exists() or args.output.resolve() == args.feature_cache.resolve():
        parser.error("Choose a fresh output path separate from the cache.")

    import torch
    from scripts.train_clip_triplet import choose_device, validate_mining_labels
    from src.training_data import FashionTripletDataset
    from src.vision_cache import load_vision_features
    from src.vit_embedding import GarmentProjection, load_vit_checkpoint, make_vit_image_processor

    model, _ = load_vit_checkpoint(args.checkpoint)
    width = model.visual_projection.out_features
    if width != 256:
        parser.error("This scratch ViT benchmark requires 256 outputs.")
    model.pooling = args.pooling or model.pooling
    model.garment_details = args.garment_details or model.garment_details
    device = choose_device(torch, args.device)
    training = FashionTripletDataset(args.train_triplets.resolve())
    indexes = list(range(len(training)))
    validate_mining_labels(training.triplets, indexes)
    if args.local_pairs_only or args.train_metadata:
        tuning = FashionTripletDataset(args.tuning_triplets.resolve())
        held_out = {
            row[role]["item_group_id"]
            for row in tuning.triplets for role in ("anchor", "positive", "negative")
        }
    if args.train_metadata:
        groups = collect_views(json.loads(args.train_metadata.read_text()), training.triplets, held_out)
        paths = {path for group in groups for domain in group for path in domain}
        pair_count = sum(len(users) * len(shops) for users, shops in groups)
        print(f"{pair_count} matches from {len(groups)} garments, {len(paths)} crops.", flush=True)
    elif args.local_pairs_only:
        indexes = select_pairs(training, held_out)
        if len(indexes) < 2:
            parser.error("At least two distinct local garment pairs are required.")
        print(f"Selected {len(indexes)} local pairs from {len(training)} triplets.", flush=True)
    if not args.train_metadata:
        anchors = [training.image_path(i, "anchor") for i in indexes]
        positives = [training.image_path(i, "positive") for i in indexes]
        paths = set(anchors + positives)
        pair_count = len(indexes)
    features = load_vision_features(
        paths, args.feature_cache, model.vision_model.to(device),
        make_vit_image_processor(), device, batch_size=32, vit_pooling=model.pooling,
        include_details=model.garment_details,
    )
    model.cpu()
    if args.train_metadata:
        center, weight = fit_multiview_projection(
            groups, features, width, args.ridge, balance=args.balance_garments,
            agreement_power=args.agreement_power
        )
    else:
        center, weight = fit_paired_projection(
            torch.stack([features[path] for path in anchors]),
            torch.stack([features[path] for path in positives]),
            width, args.ridge, agreement_power=args.agreement_power,
        )
    model.visual_projection = GarmentProjection(len(center), width)
    model.visual_projection.center = center
    with torch.no_grad():
        model.visual_projection.weight.copy_(weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selection = {"pair_indexes": indexes} if args.local_pairs_only else {}
    if args.train_metadata:
        selection = {
            "train_metadata": str(args.train_metadata),
            "garment_count": len(groups),
            "crop_count": len(paths),
            "balance_garments": args.balance_garments,
        }
    if args.store_reference_users:
        users = sorted({path for user_paths, _ in groups for path in user_paths})
        with torch.no_grad():
            projected = model.visual_projection(torch.stack([features[p] for p in users]))
            selection["reference_users"] = torch.nn.functional.normalize(projected, dim=1)
            selection["reference_user_count"] = len(users)
    with args.output.open("xb") as output:
        torch.save({
            "model_name": VIT_MODEL_NAME,
            "embedding_size": width,
            "pooling": model.pooling,
            "garment_details": model.garment_details,
            "backbone_source": str(args.checkpoint),
            "train_triplets": str(args.train_triplets),
            "training_pairs": pair_count,
            **selection,
            "projection_fit": "symmetric-pair-correlation",
            "ridge": args.ridge,
            "agreement_power": args.agreement_power,
            "model_state_dict": model.state_dict(),
        }, output)
    print(f"Saved projection from {pair_count} training pairs to {args.output}")


if __name__ == "__main__":
    main()

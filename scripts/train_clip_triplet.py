"""Train image embeddings on fashion triplets."""

import argparse
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLIP_MODEL_NAME, VIT_DEFAULT_POOLING, VIT_EMBEDDING_SIZE, VIT_EMBEDDING_SIZES,
    VIT_MODEL_NAME, VIT_POOLING_MODES,
)

TRIPLET_ROLES = ("anchor", "positive", "negative")
BATCH_SOFTMAX_TEMPERATURE = 0.1


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train fashion retrieval embeddings on prepared triplets."
    )
    parser.add_argument(
        "--model",
        choices=("clip", VIT_MODEL_NAME),
        default="clip",
        help="Train CLIP's projection or train ViT-B/16 from scratch."
    )
    parser.add_argument(
        "--vit-head-from",
        help="Freeze this scratch ViT checkpoint and train its projection on cached features."
    )
    parser.add_argument(
        "--center-features", action="store_true",
        help="Subtract the average training crop features before projecting a frozen ViT."
    )
    parser.add_argument(
        "--whiten-pairs", action="store_true",
        help="After frozen ViT training, downweight directions that vary across matching photos."
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        choices=VIT_EMBEDDING_SIZES,
        help="ViT-B/16 projection output size (default: 256)."
    )
    parser.add_argument(
        "--pooling",
        choices=VIT_POOLING_MODES,
        help="ViT-B/16 image summary: CLS token (default), patch mean or patch mean and spread."
    )
    parser.add_argument(
        "--train-triplets",
        default="data/processed/deepfashion2_train_triplets.json",
        help="Training triplet manifest."
    )
    parser.add_argument(
        "--tuning-triplets",
        default="data/processed/deepfashion2_tuning_triplets.json",
        help="Identity-separated tuning triplet manifest."
    )
    parser.add_argument(
        "--output",
        help="Where to save the model's checkpoint (default: model-specific smoke checkpoint)."
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=64,
        help="Training triplets used by this run (default: 64)."
    )
    parser.add_argument(
        "--tuning-limit",
        type=int,
        default=32,
        help="Tuning triplets used by this run (default: 32)."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Triplets per batch, with three images per triplet."
    )
    parser.add_argument(
        "--feature-cache",
        help="SQLite path for reusing frozen CLIP or scratch ViT image features."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of passes through the selected training triplets."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="AdamW learning rate for trainable weights."
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.2,
        help="Required cosine-distance gap between positive and negative."
    )
    parser.add_argument(
        "--loss", choices=("triplet", "batch-softmax"), default="triplet",
        help="Train on a single negative or rank the match against all eligible batch negatives."
    )
    parser.add_argument(
        "--temperature", type=float,
        help="Scale cosine scores for batch softmax. Lower values emphasize closer competitors (default 0.1)."
    )
    parser.add_argument(
        "--negative-mining",
        choices=("manifest", "in-batch", "semi-hard"),
        default="manifest",
        help="Use prepared negatives, in-batch hard negatives, or in-batch semi-hard negatives."
    )
    parser.add_argument(
        "--batch-by-category",
        action="store_true",
        help="Group training triplets by garment category, mixing only leftover examples."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for repeatable sampling and batch order."
    )
    parser.add_argument(
        "--init-seed",
        type=int,
        help="Override only the ViT starting weights while keeping --seed for data and batches."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Training device (default: auto)."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default: 0 for macOS safety)."
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=5,
        help="Print training progress every N batches."
    )

    args = parser.parse_args()
    positive_integer_fields = (
        "train_limit",
        "tuning_limit",
        "batch_size",
        "epochs",
        "log_every"
    )
    for field in positive_integer_fields:
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.margin < 0:
        parser.error("--margin cannot be negative.")
    if args.loss == "batch-softmax" and args.negative_mining != "manifest":
        parser.error("--loss batch-softmax already uses all eligible negatives. Omit --negative-mining.")
    if args.temperature is not None:
        if args.loss != "batch-softmax":
            parser.error("--temperature requires --loss batch-softmax.")
        if not math.isfinite(args.temperature) or args.temperature <= 0:
            parser.error("--temperature must be finite and positive.")
    else:
        args.temperature = BATCH_SOFTMAX_TEMPERATURE
    if args.vit_head_from:
        if args.model != VIT_MODEL_NAME or not args.feature_cache or not args.output:
            parser.error("--vit-head-from requires --model vit-b16-scratch, --feature-cache and --output.")
        if any(value is not None for value in (args.pooling, args.embedding_size, args.init_seed)):
            parser.error("The frozen ViT checkpoint determines pooling, embedding size and initialization.")
        source = resolve_from_project(args.vit_head_from).resolve()
        if source in (
            resolve_from_project(args.output).resolve(),
            resolve_from_project(args.feature_cache).resolve(),
        ):
            parser.error("Keep the input ViT checkpoint separate from the output and cache.")
    elif args.center_features or args.whiten_pairs:
        parser.error("--center-features and --whiten-pairs require --vit-head-from.")
    if args.embedding_size is not None and args.model != VIT_MODEL_NAME:
        parser.error("--embedding-size requires --model vit-b16-scratch.")
    if args.pooling is not None and args.model != VIT_MODEL_NAME:
        parser.error("--pooling requires --model vit-b16-scratch.")
    if args.init_seed is not None and args.model != VIT_MODEL_NAME:
        parser.error("--init-seed requires --model vit-b16-scratch.")
    if args.init_seed is None:
        args.init_seed = args.seed
    if args.pooling is None:
        args.pooling = VIT_DEFAULT_POOLING
    if args.model == VIT_MODEL_NAME and args.embedding_size is None:
        args.embedding_size = VIT_EMBEDDING_SIZE
    if args.output is None:
        if args.model == "clip":
            checkpoint_name = "clip_triplet_smoke.pt"
        else:
            suffix = ""
            if args.embedding_size != VIT_EMBEDDING_SIZE:
                suffix += f"_{args.embedding_size}d"
            if args.pooling != VIT_DEFAULT_POOLING:
                suffix += f"_{args.pooling}"
            checkpoint_name = f"vit_b16_triplet{suffix}_smoke.pt"
        args.output = f"data/processed/checkpoints/{checkpoint_name}"
    if args.feature_cache and args.model == VIT_MODEL_NAME and not args.vit_head_from:
        parser.error("--feature-cache requires --vit-head-from for a scratch ViT.")
    if (
        args.feature_cache
        and resolve_from_project(args.feature_cache).resolve()
        == resolve_from_project(args.output).resolve()
    ):
        parser.error("--feature-cache and --output must be different files.")

    return args


def resolve_from_project(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def choose_subset_indexes(length: int, limit: int, seed: int) -> list[int]:
    """Choose a repeatable sample without changing the source manifest."""
    if limit >= length:
        return list(range(length))

    random_generator = random.Random(seed)
    return sorted(random_generator.sample(range(length), limit))


class CategoryBatchSampler:
    """Shuffle within categories and use every selected triplet once per epoch."""

    def __init__(self, categories: list[int], batch_size: int, seed: int):
        self.indexes_by_category = defaultdict(list)
        for index, category in enumerate(categories):
            if type(category) is not int:
                raise ValueError("Category batching requires source category IDs for training triplets.")
            self.indexes_by_category[category].append(index)
        self.count = len(categories)
        self.batch_size = batch_size
        self.random = random.Random(seed)

    def __iter__(self):
        batches = []
        tails = []
        for indexes in self.indexes_by_category.values():
            shuffled = indexes.copy()
            self.random.shuffle(shuffled)
            full_count = len(shuffled) - len(shuffled) % self.batch_size
            batches.extend(
                shuffled[start:start + self.batch_size]
                for start in range(0, full_count, self.batch_size)
            )
            tails.append(shuffled[full_count:])

        self.random.shuffle(tails)
        leftovers = [index for tail in tails for index in tail]
        batches.extend(
            leftovers[start:start + self.batch_size]
            for start in range(0, len(leftovers), self.batch_size)
        )
        self.random.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (self.count + self.batch_size - 1) // self.batch_size


def collate_triplets(samples: list[dict]) -> dict[str, list]:
    """Group the images or cached features by triplet role."""
    batch = {
        role: [sample[role] for sample in samples]
        for role in TRIPLET_ROLES
    }
    for role in TRIPLET_ROLES:
        batch[f"{role}_id"] = [
            sample[f"{role}_id"]
            for sample in samples
        ]
        batch[f"{role}_group_id"] = [sample.get(f"{role}_group_id") for sample in samples]
    batch["source_category_id"] = [sample.get("source_category_id") for sample in samples]
    return batch


def validate_mining_labels(triplets: list[dict], indexes: list[int]) -> None:
    """Check that every selected triplet has a known positive and a valid fallback negative."""
    for index in indexes:
        triplet = triplets[index]
        category = triplet.get("source_category_id")
        items = [triplet[role] for role in TRIPLET_ROLES]
        groups = [item.get("item_group_id") for item in items]
        if not all(isinstance(group, str) and group.strip() for group in groups):
            raise ValueError(f"Training triplet {index} needs garment group IDs for in-batch mining.")
        anchor_group, positive_group, negative_group = groups
        if anchor_group != positive_group or anchor_group == negative_group:
            raise ValueError(f"Training triplet {index} has inconsistent garment group IDs.")
        if type(category) is not int or not all(
            item.get("source_category_id") == category for item in items
        ):
            raise ValueError(f"Training triplet {index} needs matching source category IDs.")


def eligible_negatives(torch, batch, device):
    """Match the candidate order used by both in-batch objectives."""
    candidate_groups = batch["negative_group_id"] + batch["positive_group_id"]
    categories = batch["source_category_id"]
    return torch.tensor([
        [group != other_group and category == other_category
         for other_group, other_category in zip(candidate_groups, categories * 2)]
        for group, category in zip(batch["anchor_group_id"], categories)
    ], device=device, dtype=torch.bool)


def batch_softmax_loss(
    torch, functional, anchor, positive, negative, batch, temperature=BATCH_SOFTMAX_TEMPERATURE
):
    """Rank each paired positive against all eligible shop crops in this batch."""
    candidates = torch.cat((negative, positive))
    allowed = eligible_negatives(torch, batch, anchor.device)
    similarities = (anchor @ candidates.T).masked_fill(~allowed, -torch.inf)
    # Include the paired positive exactly once, even if its identity repeats.
    correct = (anchor * positive).sum(dim=1, keepdim=True)
    logits = torch.cat((correct, similarities), dim=1) / temperature
    targets = torch.zeros(len(anchor), dtype=torch.long, device=anchor.device)
    return functional.cross_entropy(logits, targets)


def choose_in_batch_negatives(torch, anchor, positive, negative, batch, *, semi_hard=False):
    """Mine same-category shop crops with a different garment identity."""
    candidates = torch.cat((negative, positive))
    allowed = eligible_negatives(torch, batch, anchor.device)

    with torch.no_grad():
        similarities = anchor @ candidates.T
        original_index = torch.arange(len(anchor), device=anchor.device)
        if semi_hard:
            positive_similarity = (anchor * positive).sum(dim=1, keepdim=True)
            farther = allowed & (similarities < positive_similarity)
            closest_farther = similarities.masked_fill(~farther, -torch.inf).argmax(dim=1)
            # If every eligible negative is closer than the positive, choose
            # the farthest eligible one to avoid the hardest violation.
            farthest = similarities.masked_fill(~allowed, torch.inf).argmin(dim=1)
            selected = torch.where(farther.any(dim=1), closest_farther, farthest)
            selected_similarity = similarities.gather(1, selected[:, None]).squeeze(1)
            selected = torch.where(
                selected_similarity == similarities.diagonal(), original_index, selected
            )
        else:
            best_similarity, best_index = similarities.masked_fill(~allowed, -torch.inf).max(dim=1)
            # Keep the manifest choice if another crop ties it or no closer crop exists.
            selected = torch.where(best_similarity > similarities.diagonal(), best_index, original_index)
        replaced = (selected != original_index).sum().item()

    return candidates.index_select(0, selected), replaced


def choose_device(torch, requested_device: str):
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")

    if requested_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device("mps")

    if requested_device == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def freeze_everything_except_projection(model) -> tuple[int, int]:
    """Freeze the ViT and leave only the final image projection trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.visual_projection.parameters():
        parameter.requires_grad = True

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total


def encode_triplet_batch(torch, functional, model, processor, batch, device):
    """Encode all three triplet roles with the same model weights."""
    batch_size = len(batch["anchor"])
    samples = [
        sample
        for role in TRIPLET_ROLES
        for sample in batch[role]
    ]
    if processor is None:
        features = torch.stack(samples).to(
            device=device, dtype=model.visual_projection.weight.dtype
        )
        image_embeds = model.visual_projection(features)
    else:
        pixel_values = processor(
            images=samples,
            return_tensors="pt"
        ).pixel_values.to(device)
        output = model(pixel_values=pixel_values)
        image_embeds = output if isinstance(output, torch.Tensor) else output.image_embeds

    embeddings = functional.normalize(image_embeds, p=2, dim=-1)
    return embeddings.split(batch_size, dim=0)


def cosine_triplet_loss(torch, functional, anchor, positive, negative, margin):
    """Return mean triplet loss plus distances used for reporting."""
    positive_distances = 1 - (anchor * positive).sum(dim=-1)
    negative_distances = 1 - (anchor * negative).sum(dim=-1)
    losses = functional.relu(
        positive_distances - negative_distances + margin
    )
    return losses.mean(), positive_distances, negative_distances, losses


def run_epoch(
    torch,
    functional,
    model,
    processor,
    loader,
    device,
    margin: float,
    optimizer=None,
    log_every: int = 5,
    negative_mining: str = "manifest",
    objective: str = "triplet",
    temperature: float = BATCH_SOFTMAX_TEMPERATURE,
) -> dict[str, float]:
    """Train when an optimizer is provided; otherwise only measure loss."""
    is_training = optimizer is not None
    mine_negatives = negative_mining != "manifest"
    semi_hard = negative_mining == "semi-hard"
    model.train(is_training)

    # Keep frozen encoder outputs stable while CLIP's projection trains.
    if not any(parameter.requires_grad for parameter in model.vision_model.parameters()):
        model.vision_model.eval()

    total_loss = 0.0
    total_positive_distance = 0.0
    total_negative_distance = 0.0
    total_active_triplets = 0
    total_replacements = 0
    total_semi_hard = 0
    total_hard = 0
    total_triplets = 0

    for batch_number, batch in enumerate(loader, start=1):
        if is_training:
            # PyTorch accumulates gradients by default. Clearing them here
            # ensures this batch updates the weights using only its own loss.
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            anchor, positive, negative = encode_triplet_batch(
                torch=torch,
                functional=functional,
                model=model,
                processor=processor,
                batch=batch,
                device=device
            )
            if mine_negatives:
                negative, replaced = choose_in_batch_negatives(
                    torch, anchor, positive, negative, batch, semi_hard=semi_hard
                )
                total_replacements += replaced
            # Keep the triplet distances and margin diagnostics comparable across runs.
            loss, positive_distances, negative_distances, losses = (
                cosine_triplet_loss(
                    torch=torch,
                    functional=functional,
                    anchor=anchor,
                    positive=positive,
                    negative=negative,
                    margin=margin
                )
            )

            if objective == "batch-softmax":
                loss = batch_softmax_loss(
                    torch, functional, anchor, positive, negative, batch, temperature
                )

        if is_training:
            # Backpropagation follows every operation that produced `loss`
            # and stores d(loss)/d(weight) in each trainable parameter's grad.
            loss.backward()

            # AdamW uses those gradients to take one small step that should
            # reduce the loss on future batches.
            optimizer.step()

        batch_triplets = len(batch["anchor"])
        total_triplets += batch_triplets
        total_loss += loss.item() * batch_triplets
        total_positive_distance += positive_distances.sum().item()
        total_negative_distance += negative_distances.sum().item()
        total_active_triplets += (losses > 0).sum().item()
        if semi_hard:
            farther = negative_distances > positive_distances
            total_semi_hard += (farther & (losses > 0)).sum().item()
            total_hard += (~farther).sum().item()

        if is_training and (
            batch_number % log_every == 0
            or batch_number == len(loader)
        ):
            print(
                f"Training batch {batch_number}/{len(loader)} | "
                f"loss {total_loss / total_triplets:.4f}",
                flush=True
            )

    metrics = {
        "loss": total_loss / total_triplets,
        "positive_distance": total_positive_distance / total_triplets,
        "negative_distance": total_negative_distance / total_triplets,
        "active_triplet_fraction": total_active_triplets / total_triplets,
        "triplets": total_triplets
    }
    if mine_negatives:
        metrics["negative_replacement_fraction"] = total_replacements / total_triplets
    if semi_hard:
        metrics["semi_hard_fraction"] = total_semi_hard / total_triplets
        metrics["hard_fallback_fraction"] = total_hard / total_triplets
        metrics["easy_fallback_fraction"] = (
            total_triplets - total_semi_hard - total_hard
        ) / total_triplets
    return metrics


def print_metrics(label: str, metrics: dict[str, float]):
    print(label)
    print(f"  Triplets: {metrics['triplets']}")
    print(f"  Loss: {metrics['loss']:.4f}")
    print(
        "  Anchor-positive cosine distance: "
        f"{metrics['positive_distance']:.4f}"
    )
    print(
        "  Anchor-negative cosine distance: "
        f"{metrics['negative_distance']:.4f}"
    )
    print(
        "  Triplets still violating the margin: "
        f"{metrics['active_triplet_fraction']:.1%}"
    )
    if "negative_replacement_fraction" in metrics:
        print(f"  Negatives replaced from the batch: {metrics['negative_replacement_fraction']:.1%}")
    if "semi_hard_fraction" in metrics:
        print(f"  Semi-hard negatives: {metrics['semi_hard_fraction']:.1%}")
        print(f"  Hard fallback negatives: {metrics['hard_fallback_fraction']:.1%}")
        print(f"  Easy fallback negatives: {metrics['easy_fallback_fraction']:.1%}")


def whiten_training_pairs(torch, projection, dataset, indexes):
    """Fold regularized within-garment whitening into the existing projection."""
    # The projection center cancels in a difference. Only selected training
    # pairs enter the scatter matrix, even when the cache includes tuning rows.
    with torch.no_grad():
        differences = torch.stack([
            dataset.cached_features[dataset.image_path(index, "anchor")]
            - dataset.cached_features[dataset.image_path(index, "positive")]
            for index in indexes
        ])
        weight = projection.weight.detach().cpu().double()
        projected = differences.double() @ weight.T
        scatter = projected.T @ projected / len(indexes)
        eigenvalues, directions = torch.linalg.eigh(scatter)
        ridge = 0.1 * eigenvalues.mean()
        if not torch.isfinite(ridge) or ridge <= 0:
            raise ValueError("Whitening needs nonzero variation between training pairs.")
        scales = (eigenvalues.clamp_min(0) + ridge).rsqrt()
        transform = (directions * scales) @ directions.T
        projection.weight.copy_(transform @ weight)
        return ridge.item()


def main() -> int:
    args = parse_args()

    # Heavy ML imports happen after argument parsing so `--help` stays fast and
    # environment problems are easier to locate.
    print("Importing PyTorch and Transformers...", flush=True)
    import torch
    import torch.nn.functional as functional
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Subset
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from src.training_data import FashionTripletDataset

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = choose_device(torch, args.device)
    print(f"Using device: {device}", flush=True)

    training_dataset = FashionTripletDataset(
        resolve_from_project(args.train_triplets)
    )
    tuning_dataset = FashionTripletDataset(
        resolve_from_project(args.tuning_triplets)
    )
    training_indexes = choose_subset_indexes(
        len(training_dataset),
        args.train_limit,
        args.seed
    )
    tuning_indexes = choose_subset_indexes(
        len(tuning_dataset),
        args.tuning_limit,
        args.seed + 1
    )
    mine_negatives = args.negative_mining != "manifest"
    if mine_negatives or args.loss == "batch-softmax":
        validate_mining_labels(training_dataset.triplets, training_indexes)

    generator = torch.Generator().manual_seed(args.seed)
    loader_settings = {
        "num_workers": args.num_workers,
        "collate_fn": collate_triplets,
        "pin_memory": device.type == "cuda"
    }
    training_subset = Subset(training_dataset, training_indexes)
    if args.batch_by_category:
        categories = [
            training_dataset.triplets[index].get("source_category_id")
            for index in training_indexes
        ]
        training_loader = DataLoader(
            training_subset,
            batch_sampler=CategoryBatchSampler(categories, args.batch_size, args.seed),
            generator=generator,
            **loader_settings
        )
    else:
        training_loader = DataLoader(
            training_subset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            **loader_settings
        )
    tuning_loader = DataLoader(
        Subset(tuning_dataset, tuning_indexes),
        batch_size=args.batch_size,
        shuffle=False,
        **loader_settings
    )

    if args.vit_head_from:
        from src.vit_embedding import load_vit_checkpoint, make_vit_image_processor

        model, source_metadata = load_vit_checkpoint(resolve_from_project(args.vit_head_from))
        model = model.to(device)
        processor = make_vit_image_processor()
        trainable_parameters, total_parameters = freeze_everything_except_projection(model)
        training_scope = f"projection only, frozen scratch ViT from {args.vit_head_from}"
    elif args.model == VIT_MODEL_NAME:
        from src.vit_embedding import ViTB16EmbeddingModel, make_vit_image_processor

        print(f"Initializing ViT-B/16 from random weights with {args.embedding_size} outputs.", flush=True)
        print(f"Pooling: {args.pooling}", flush=True)
        print(f"Starting weights seed: {args.init_seed}", flush=True)
        # Initialize on CPU without advancing the training random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.init_seed)
            model = ViTB16EmbeddingModel(
                embedding_size=args.embedding_size, pooling=args.pooling
            )
        model = model.to(device)
        processor = make_vit_image_processor()
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = total_parameters
        training_scope = "backbone and projection"
    else:
        print(f"Loading pretrained model: {CLIP_MODEL_NAME}", flush=True)
        processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL_NAME)
        model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_NAME).to(device)
        trainable_parameters, total_parameters = freeze_everything_except_projection(model)
        training_scope = "visual projection only"
    print(
        f"Trainable parameters: {trainable_parameters:,}/"
        f"{total_parameters:,} ({training_scope})",
        flush=True
    )

    if args.feature_cache:
        from src.vision_cache import load_vision_features

        image_paths = {
            dataset.image_path(index, role)
            for dataset, indexes in (
                (training_dataset, training_indexes),
                (tuning_dataset, tuning_indexes)
            )
            for index in indexes
            for role in TRIPLET_ROLES
        }
        features = load_vision_features(
            image_paths, resolve_from_project(args.feature_cache),
            model.vision_model, processor, device, batch_size=32,
            vit_pooling=model.pooling if args.vit_head_from else None,
            include_details=bool(args.vit_head_from and model.garment_details),
        )
        if args.center_features:
            # One vote per distinct training crop. Never fit the mean on tuning or search.
            training_paths = sorted({
                training_dataset.image_path(index, role)
                for index in training_indexes for role in TRIPLET_ROLES
            })
            center = torch.stack([features[path] for path in training_paths]).mean(dim=0)
            model.visual_projection.center = center.to(device)
        training_dataset.cached_features = features
        tuning_dataset.cached_features = features
        processor = None
        print("Training from cached frozen vision features.", flush=True)

    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate
    )
    initial_projection_weight = (
        model.visual_projection.weight.detach().cpu().clone()
    )
    if args.model == VIT_MODEL_NAME:
        patch_weight = model.vision_model.embeddings.patch_embeddings.projection.weight
        initial_patch_weight = patch_weight.detach().cpu().clone()

    baseline_metrics = run_epoch(
        torch=torch,
        functional=functional,
        model=model,
        processor=processor,
        loader=tuning_loader,
        device=device,
        margin=args.margin
    )
    print_metrics("Tuning metrics before training", baseline_metrics)
    if args.loss == "batch-softmax":
        print("Training with batch softmax. Tuning uses fixed triplet loss.")
    if mine_negatives:
        print(f"Mining {args.negative_mining} same-category negatives. Tuning uses fixed triplets.")
    if args.batch_by_category:
        print("Grouping training triplets by garment category.")

    training_metrics = None
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        training_metrics = run_epoch(
            torch=torch,
            functional=functional,
            model=model,
            processor=processor,
            loader=training_loader,
            device=device,
            margin=args.margin,
            optimizer=optimizer,
            log_every=args.log_every,
            negative_mining=args.negative_mining,
            objective=args.loss,
            temperature=args.temperature,
        )
        print_metrics("Training metrics", training_metrics)

    if args.whiten_pairs:
        whitening_ridge = whiten_training_pairs(
            torch, model.visual_projection, training_dataset, training_indexes
        )
        print(f"Training-pair whitening ridge: {whitening_ridge:.8f}")

    final_tuning_metrics = run_epoch(
        torch=torch,
        functional=functional,
        model=model,
        processor=processor,
        loader=tuning_loader,
        device=device,
        margin=args.margin
    )
    print_metrics("Tuning metrics after training", final_tuning_metrics)
    projection_weight_change = torch.linalg.vector_norm(
        model.visual_projection.weight.detach().cpu()
        - initial_projection_weight
    ).item()
    print(
        "Visual projection weight change (L2 norm): "
        f"{projection_weight_change:.6f}"
    )

    output_path = resolve_from_project(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_name": VIT_MODEL_NAME if args.model == VIT_MODEL_NAME else CLIP_MODEL_NAME,
        "margin": args.margin,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "used_feature_cache": bool(args.feature_cache),
        "training_metrics": training_metrics,
        "baseline_tuning_metrics": baseline_metrics,
        "final_tuning_metrics": final_tuning_metrics,
        "projection_weight_change": projection_weight_change
    }
    if mine_negatives:
        checkpoint["negative_mining"] = args.negative_mining
    if args.loss == "batch-softmax":
        checkpoint["loss"] = args.loss
        checkpoint["temperature"] = args.temperature
    if args.batch_by_category:
        checkpoint["batch_by_category"] = True
    if args.model == VIT_MODEL_NAME:
        patch_weight_change = torch.linalg.vector_norm(
            patch_weight.detach().cpu() - initial_patch_weight
        ).item()
        print(f"Backbone patch weight change (L2 norm): {patch_weight_change:.6f}")
        checkpoint["backbone_patch_weight_change"] = patch_weight_change
        checkpoint["embedding_size"] = model.visual_projection.out_features
        checkpoint["pooling"] = model.pooling
        checkpoint["garment_details"] = model.garment_details
        checkpoint["seed"] = args.seed
        if args.vit_head_from:
            checkpoint["backbone_source"] = args.vit_head_from
            checkpoint["init_seed"] = source_metadata.get("init_seed")
            checkpoint["centered_features"] = model.visual_projection.center is not None
            if args.whiten_pairs:
                checkpoint["pair_whitening_ridge"] = whitening_ridge
        else:
            checkpoint["init_seed"] = args.init_seed
        checkpoint["model_state_dict"] = {
            key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
        }
    else:
        checkpoint["visual_projection_state_dict"] = {
            key: tensor.detach().cpu() for key, tensor in model.visual_projection.state_dict().items()
        }
    torch.save(checkpoint, output_path)
    print(f"Checkpoint written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""ViT-B/16 garment embeddings with randomly initialized weights."""

from pathlib import Path

import torch
from transformers import ViTConfig, ViTImageProcessor, ViTModel

from src.config import (
    VIT_DEFAULT_POOLING, VIT_EMBEDDING_SIZE, VIT_EMBEDDING_SIZES, VIT_MODEL_NAME,
    VIT_POOLING_MODES,
)
from src.garment_details import DETAIL_WIDTH


VIT_IMAGE_SIZE = 224


def pooled_width(hidden_size: int, pooling: str) -> int:
    """Count the encoder features before the final search projection."""
    return hidden_size * 2 if pooling == "mean-std" else hidden_size


def pool_vit_tokens(hidden_states: torch.Tensor, pooling: str) -> torch.Tensor:
    """Use the same token selection in image search and cached training."""
    if pooling == "mean-std":
        patches = hidden_states[:, 1:]
        # Every crop has the full patch grid. A constant feature has zero spread.
        return torch.cat((patches.mean(dim=1), patches.std(dim=1, correction=0)), dim=-1)
    if pooling == "mean":
        return hidden_states[:, 1:].mean(dim=1)
    if pooling == "cls":
        return hidden_states[:, 0]
    raise ValueError(f"Unsupported ViT pooling mode: {pooling}")


class GarmentProjection(torch.nn.Linear):
    """Optionally subtract a fixed training-set mean before projection."""

    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)
        self.register_buffer("center", None)

    def forward(self, features):
        if self.center is not None:
            features = features - self.center
        return super().forward(features)


class ViTB16EmbeddingModel(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int = VIT_EMBEDDING_SIZE,
        *,
        pooling: str = VIT_DEFAULT_POOLING,
        garment_details: bool = False,
    ):
        super().__init__()
        if type(embedding_size) is not int or embedding_size not in VIT_EMBEDDING_SIZES:
            raise ValueError(f"Unsupported ViT-B/16 embedding size: {embedding_size}")
        if pooling not in VIT_POOLING_MODES:
            raise ValueError(f"Unsupported ViT-B/16 pooling mode: {pooling}")
        if type(garment_details) is not bool:
            raise ValueError("Expected a boolean garment_details setting.")
        self.pooling = pooling
        self.garment_details = garment_details
        config = ViTConfig(
            image_size=VIT_IMAGE_SIZE,
            patch_size=16,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
        )
        self.vision_model = ViTModel(config, add_pooling_layer=False)
        width = pooled_width(config.hidden_size, pooling) + (DETAIL_WIDTH if garment_details else 0)
        self.visual_projection = GarmentProjection(width, embedding_size)

    def forward(self, pixel_values: torch.Tensor, *, details: torch.Tensor | None = None) -> torch.Tensor:
        if self.garment_details != (details is not None):
            raise ValueError("Crop details must match the ViT checkpoint configuration.")
        hidden_states = self.vision_model(pixel_values=pixel_values).last_hidden_state
        features = pool_vit_tokens(hidden_states, self.pooling)
        if details is not None:
            features = torch.cat((features, details), dim=1)
        return self.visual_projection(features)


def make_vit_image_processor():
    """Use the same input size and pixel preprocessing in training and search."""
    return ViTImageProcessor(size={"height": VIT_IMAGE_SIZE, "width": VIT_IMAGE_SIZE})


def load_vit_checkpoint(checkpoint_path: Path) -> tuple[ViTB16EmbeddingModel, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_name") != VIT_MODEL_NAME:
        raise ValueError("Checkpoint model does not match ViT-B/16 from scratch.")

    state = checkpoint.pop("model_state_dict", None)
    if not isinstance(state, dict):
        raise ValueError("ViT-B/16 checkpoint is missing model_state_dict.")

    # The original checkpoints predate the size field and use 256 outputs.
    model = ViTB16EmbeddingModel(
        embedding_size=checkpoint.get("embedding_size", VIT_EMBEDDING_SIZE),
        pooling=checkpoint.get("pooling", VIT_DEFAULT_POOLING),
        garment_details=checkpoint.get("garment_details", False),
    )
    if "visual_projection.center" in state:
        model.visual_projection.center = torch.zeros(model.visual_projection.in_features)
    references = checkpoint.pop("reference_users", None)
    if references is not None:
        if (
            not isinstance(references, torch.Tensor) or references.ndim != 2
            or references.shape[1] != model.visual_projection.out_features
            or len(references) != checkpoint.get("reference_user_count")
            or not references.is_floating_point() or not torch.isfinite(references).all()
        ):
            raise ValueError("Invalid training reference vectors in ViT checkpoint.")
        # Keep vectors out of JSON reports and out of the encoder's cache key.
        model.register_buffer("reference_users", references, persistent=False)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint weights do not match the ViT-B/16 model.") from error
    return model, checkpoint

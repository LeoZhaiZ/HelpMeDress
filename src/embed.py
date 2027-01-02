from PIL import Image
import torch
import numpy as np
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel

from src.config import (
    CLIP_MODEL_NAME, EMBEDDING_SIZE, VIT_DEFAULT_POOLING, VIT_EMBEDDING_SIZE, VIT_MODEL_NAME,
)


def load_visual_projection_checkpoint(
    model,
    checkpoint_path: str | Path,
    expected_model_name: str = CLIP_MODEL_NAME
) -> dict:
    """Load a trusted projection-only training checkpoint into CLIP."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Could not find projection checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Projection checkpoint must contain a dictionary.")

    checkpoint_model_name = checkpoint.get("model_name")
    if checkpoint_model_name != expected_model_name:
        raise ValueError(
            "Checkpoint model does not match the embedding model: "
            f"expected {expected_model_name}, got {checkpoint_model_name}"
        )

    projection_state = checkpoint.get("visual_projection_state_dict")
    if not isinstance(projection_state, dict):
        raise ValueError(
            "Checkpoint is missing visual_projection_state_dict."
        )

    try:
        model.visual_projection.load_state_dict(
            projection_state,
            strict=True
        )
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint projection weights do not match this CLIP model."
        ) from error

    # Keep the useful training measurements without retaining another copy of
    # the tensor state in service metadata.
    return {
        key: value
        for key, value in checkpoint.items()
        if key != "visual_projection_state_dict"
    }


class EmbeddingService:
    """
    Turns clothing images into embeddings.

    An embedding is a list of numbers that represents the visual meaning
    of an image. Similar clothing items should have similar embeddings.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        model_name: str = CLIP_MODEL_NAME,
        *,
        untrained_seed: int | None = None,
        untrained_embedding_size: int | None = None,
        untrained_pooling: str | None = None,
        three_view: bool = False,
    ):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.checkpoint_metadata = None
        if three_view and model_name != VIT_MODEL_NAME:
            raise ValueError("Three-view encoding requires the scratch ViT.")
        self.three_view = three_view

        if untrained_embedding_size is not None and untrained_seed is None:
            raise ValueError("Selecting the untrained embedding size requires an untrained seed.")
        if untrained_pooling is not None and untrained_seed is None:
            raise ValueError("Selecting the untrained pooling mode requires an untrained seed.")

        if untrained_seed is not None and (
            model_name != VIT_MODEL_NAME or self.checkpoint_path is not None
        ):
            raise ValueError("An untrained seed requires ViT-B/16 without a checkpoint.")

        if model_name == VIT_MODEL_NAME:
            from src.vit_embedding import (
                ViTB16EmbeddingModel,
                load_vit_checkpoint,
                make_vit_image_processor,
            )

            if untrained_seed is not None:
                # Seed the same CPU initialization as the trainer without changing
                # the caller's random state or touching GPU generators.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(untrained_seed)
                    size = (
                        VIT_EMBEDDING_SIZE
                        if untrained_embedding_size is None
                        else untrained_embedding_size
                    )
                    pooling = VIT_DEFAULT_POOLING if untrained_pooling is None else untrained_pooling
                    self.model = ViTB16EmbeddingModel(embedding_size=size, pooling=pooling)
                print(f"Initialized untrained ViT-B/16 with seed {untrained_seed}.")
            elif self.checkpoint_path is not None:
                self.model, self.checkpoint_metadata = load_vit_checkpoint(self.checkpoint_path)
                print(f"Loaded trained ViT-B/16 on {self.device} from: {self.checkpoint_path}")
            else:
                raise ValueError("ViT-B/16 requires a checkpoint or an untrained seed.")
            self.processor = make_vit_image_processor()
            self.embedding_size = self.model.visual_projection.out_features
        elif model_name == CLIP_MODEL_NAME:
            self.embedding_size = EMBEDDING_SIZE
            print(f"Loading CLIP model on {self.device}...")
            self.model = CLIPModel.from_pretrained(self.model_name)
            if self.checkpoint_path is not None:
                self.checkpoint_metadata = load_visual_projection_checkpoint(
                    model=self.model,
                    checkpoint_path=self.checkpoint_path,
                    expected_model_name=self.model_name
                )
                print(f"Loaded trained visual projection from: {self.checkpoint_path}")
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
        else:
            raise ValueError(f"Unsupported embedding model: {model_name}")

        self.model = self.model.to(self.device)
        self.model.eval()

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        """Create one normalized embedding for each image in a batch."""
        if not images:
            raise ValueError("At least one image is required for embedding.")

        # The image encoders expect RGB images. Converting the whole list here
        # also makes uploads with grayscale or transparent pixels safe to use.
        rgb_images = [image.convert("RGB") for image in images]

        # Use the original crop's shape and layout for every augmented view.
        details = None
        if self.model_name == VIT_MODEL_NAME and self.model.garment_details:
            from src.garment_details import garment_details

            details = garment_details(rgb_images).to(self.device)
        embeddings = self._encode_normalized(rgb_images, details)
        if not self.three_view:
            return embeddings.tolist()

        # Encode one view at a time to keep peak encoder memory at one batch.
        embeddings += self._encode_normalized([
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in rgb_images
        ], details)
        crops = []
        for image in rgb_images:
            dx, dy = round(image.width * 0.1), round(image.height * 0.1)
            crops.append(image.crop((dx, dy, image.width - dx, image.height - dy)))
        embeddings += self._encode_normalized(crops, details)
        return self._normalize(embeddings).tolist()

    def _encode_normalized(
        self, rgb_images: list[Image.Image], details: torch.Tensor | None
    ) -> np.ndarray:
        """Normalize each view before mixing so its raw norm doesn't set its vote."""
        inputs = self.processor(
            images=rgb_images,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            if self.model_name == VIT_MODEL_NAME:
                image_features = self.model(pixel_values=inputs.pixel_values, details=details)
            else:
                image_output = self.model.get_image_features(**inputs)
                image_features = image_output.pooler_output

        return self._normalize(image_features.cpu().numpy())

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("Expected finite nonzero embedding norms.")
        return embeddings / norms

    def embed_image(self, image: Image.Image) -> list[float]:
        """Create one normalized embedding for a single image."""
        return self.embed_images([image])[0]

    def get_embedding_size(self) -> int:
        return self.embedding_size

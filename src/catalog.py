"""Create the matching embedding and search services for the app catalog."""

import hashlib
import os
from pathlib import Path

from src.config import QDRANT_COLLECTION_NAME, VIT_MODEL_NAME
from src.embed import EmbeddingService
from src.gallery_calibration import GALLERY_PENALTY_WEIGHT, REFERENCE_NEIGHBORS
from src.search import VectorSearchService


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def vit_collection_name(model, references, *, three_view: bool = False) -> str:
    """Separate scratch indexes by encoder, pooling, projection and ranking settings."""
    digest = hashlib.sha256(f"{VIT_MODEL_NAME}:{model.pooling}".encode())
    if three_view:
        digest.update(b"original:mirror:center80")
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(str((key, tensor.shape, tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if references is not None:
        digest.update(f"dot:{REFERENCE_NEIGHBORS}:{GALLERY_PENALTY_WEIGHT}".encode())
        digest.update(references.tobytes())
    return f"{QDRANT_COLLECTION_NAME}_vit_{digest.hexdigest()[:24]}"


def create_catalog_services() -> tuple[EmbeddingService, VectorSearchService]:
    """Keep catalog vectors and live queries in the same embedding space."""
    checkpoint = os.environ.get("HELPMEDRESS_CLIP_CHECKPOINT")
    vit_checkpoint = os.environ.get("HELPMEDRESS_VIT_CHECKPOINT")
    views = os.environ.get("HELPMEDRESS_VIT_VIEWS", "1")
    if views not in ("1", "3") or (views == "3" and not vit_checkpoint):
        raise ValueError("Use HELPMEDRESS_VIT_VIEWS=1 or set a scratch ViT checkpoint for 3 views.")
    if vit_checkpoint:
        if checkpoint:
            raise ValueError("Choose one checkpoint. Unset HELPMEDRESS_CLIP_CHECKPOINT or HELPMEDRESS_VIT_CHECKPOINT.")
        service = EmbeddingService(
            checkpoint_path=PROJECT_ROOT / Path(vit_checkpoint).expanduser(),
            model_name=VIT_MODEL_NAME,
            three_view=views == "3",
        )
        model = service.model
        bank = getattr(model, "reference_users", None)
        references = None if bank is None else bank.detach().cpu().float().numpy()
        return service, VectorSearchService(
            collection_name=vit_collection_name(model, references, three_view=service.three_view),
            reference_users=references,
        )
    checkpoint_path = (
        PROJECT_ROOT / Path(checkpoint).expanduser() if checkpoint else None
    )
    embedding_service = EmbeddingService(checkpoint_path=checkpoint_path)
    collection_name = QDRANT_COLLECTION_NAME

    if checkpoint_path is not None:
        # Use the projection that was actually loaded, so renaming a
        # checkpoint or changing its training metrics keeps the same index.
        projection = embedding_service.model.visual_projection.weight
        digest = hashlib.sha256(embedding_service.model_name.encode("utf-8"))
        digest.update(projection.detach().cpu().float().numpy().tobytes())
        collection_name = f"{collection_name}_clip_{digest.hexdigest()[:24]}"

    return embedding_service, VectorSearchService(collection_name=collection_name)

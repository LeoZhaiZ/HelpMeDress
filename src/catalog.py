"""Create the matching embedding and search services for the app catalog."""

import hashlib
import os
from pathlib import Path

from src.config import QDRANT_COLLECTION_NAME
from src.embed import EmbeddingService
from src.search import VectorSearchService


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_catalog_services() -> tuple[EmbeddingService, VectorSearchService]:
    """Keep catalog vectors and live queries in the same embedding space."""
    checkpoint = os.environ.get("HELPMEDRESS_CLIP_CHECKPOINT")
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

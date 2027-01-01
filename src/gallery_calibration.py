"""Shop-photo score adjustment shared by retrieval evaluation and catalog indexing."""

import numpy as np


REFERENCE_NEIGHBORS = 20
GALLERY_PENALTY_WEIGHT = 0.5


def gallery_penalties(gallery_embeddings: np.ndarray, reference_users: np.ndarray) -> np.ndarray:
    """Estimate a shop crop's typical high score using only frozen training queries."""
    if (
        reference_users.ndim != 2 or len(reference_users) < REFERENCE_NEIGHBORS
        or reference_users.shape[1] != gallery_embeddings.shape[1]
        or not np.isfinite(reference_users).all()
        or not np.allclose(np.linalg.norm(reference_users, axis=1), 1., atol=1e-4)
    ):
        raise ValueError("Expected at least 20 normalized training vectors with the gallery width.")
    penalties = np.empty(len(gallery_embeddings), dtype=np.float32)
    # Bound memory rather than holding the entire catalog by training set matrix.
    for start in range(0, len(gallery_embeddings), 128):
        scores = gallery_embeddings[start:start + 128] @ reference_users.T
        scores.partition(-REFERENCE_NEIGHBORS, axis=1)
        penalties[start:start + len(scores)] = (
            GALLERY_PENALTY_WEIGHT * scores[:, -REFERENCE_NEIGHBORS:].mean(axis=1)
        )
    return penalties

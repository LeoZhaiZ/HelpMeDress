import os
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchParams,
)

from src.config import (
    QDRANT_COLLECTION_NAME,
    QDRANT_HOST,
    QDRANT_PORT
)
from src.gallery_calibration import gallery_penalties
from src.qdrant_ids import to_qdrant_id


def catalog_client() -> QdrantClient:
    """A local directory supports a single-process demo without a Docker daemon."""
    directory = os.environ.get("HELPMEDRESS_QDRANT_PATH")
    if directory:
        path = Path(directory).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        return QdrantClient(path=str(path))
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


class VectorSearchService:
    """
    Handles Qdrant vector database logic.

    Qdrant stores clothing image embeddings and lets us search for
    the most visually similar items.
    """

    def __init__(
        self, collection_name: str = QDRANT_COLLECTION_NAME, *,
        reference_users: np.ndarray | None = None,
        client: QdrantClient | None = None,
    ):
        self.collection_name = collection_name
        self.client = client if client is not None else catalog_client()
        self.reference_users = reference_users

    def create_collection_if_needed(self, vector_size: int):
        if self.reference_users is not None:
            if self.reference_users.shape[1] != vector_size:
                raise ValueError("Gallery and calibration vectors must have the same embedding size.")
            # [query, 1] dot [garment, -penalty] gives the calibrated score.
            # Cosine distance would renormalize the extra coordinate.
            vector_size += 1
        distance = Distance.DOT if self.reference_users is not None else Distance.COSINE
        collections = self.client.get_collections().collections
        collection_names = [collection.name for collection in collections]

        if self.collection_name not in collection_names:
            print(f"Creating Qdrant collection: {self.collection_name}")

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance
                )
            )
        else:
            if self.reference_users is not None:
                config = self.client.get_collection(self.collection_name).config.params.vectors
                if config.size != vector_size or config.distance != distance:
                    raise ValueError("Existing collection is incompatible with gallery calibration.")
            print(f"Qdrant collection already exists: {self.collection_name}")

    def delete_collection_if_exists(self):
        """Delete the current collection so it can be rebuilt from scratch."""
        if self.client.collection_exists(self.collection_name):
            print(f"Deleting Qdrant collection: {self.collection_name}")
            self.client.delete_collection(
                collection_name=self.collection_name
            )
        else:
            print(f"Qdrant collection does not exist: {self.collection_name}")

    def upsert_item(self, item: dict, embedding: list[float]):
        point = PointStruct(
            id=to_qdrant_id(item["id"]),
            vector=embedding,
            payload=item
        )

        self.upsert_points([point])

    def upsert_points(self, points: list[PointStruct]):
        """Insert or update several Qdrant points in one request."""
        if not points:
            return

        if self.reference_users is not None:
            gallery = np.asarray([p.vector for p in points], dtype=np.float32)
            penalties = gallery_penalties(gallery, self.reference_users)
            points = [
                point.model_copy(update={"vector": [*point.vector, -float(penalty)]})
                for point, penalty in zip(points, penalties, strict=True)
            ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

    def count_points(self) -> int:
        """Return the exact number of points stored in the collection."""
        count_result = self.client.count(
            collection_name=self.collection_name,
            exact=True
        )

        return count_result.count

    def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 5,
        category: str | None = None
    ) -> list[dict]:
        query_filter = None

        if category:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="category",
                        match=MatchValue(value=category)
                    )
                ]
            )

        search_response = self.client.query_points(
            collection_name=self.collection_name,
            query=[*query_vector, 1.0] if self.reference_users is not None else query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            search_params=SearchParams(exact=True) if self.reference_users is not None else None,
        )

        results = search_response.points

        formatted_results = []

        for result in results:
            item = dict(result.payload)
            item["similarity_score"] = result.score
            formatted_results.append(item)

        return formatted_results

"""Central configuration values for HelpMeDress."""

# Qdrant stores and searches the catalog's image embeddings.
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION_NAME = "helpmedress_items"

# CLIP converts each clothing image into a 512-dimensional vector.
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_SIZE = 512
VIT_MODEL_NAME = "vit-b16-scratch"
VIT_EMBEDDING_SIZE = 256
VIT_EMBEDDING_SIZES = (VIT_EMBEDDING_SIZE, 512)
VIT_DEFAULT_POOLING = "cls"
VIT_POOLING_MODES = (VIT_DEFAULT_POOLING, "mean", "mean-std")

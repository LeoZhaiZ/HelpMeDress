"""Select a local demo catalog from prepared DeepFashion2 shop crops."""

import argparse
import json
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def select_shop_items(metadata: list[dict], limit: int, seed: int) -> list[dict]:
    """Keep one shop crop per labeled garment and sample in seeded order."""
    shop_items = {}

    for item in metadata:
        if not isinstance(item, dict) or item.get("source_domain") != "shop":
            continue

        split = item.get("split")
        group_id = item.get("item_group_id")
        if (
            not isinstance(split, str)
            or not isinstance(group_id, str)
            or not group_id.strip()
        ):
            continue

        # Pair and style labels identify garments within their dataset split.
        shop_items.setdefault((split, group_id), item)

    catalog = list(shop_items.values())
    random.Random(seed).shuffle(catalog)
    return catalog[:limit]


def main():
    parser = argparse.ArgumentParser(
        description="Build a shop-only catalog from prepared DeepFashion2 metadata."
    )
    parser.add_argument(
        "--metadata",
        default="data/processed/deepfashion2_train_metadata.json",
        help="Input metadata from prepare_deepfashion2.py."
    )
    parser.add_argument(
        "--output",
        default="data/processed/deepfashion2_demo_shop_catalog.json",
        help="Output metadata for batch_ingest.py."
    )
    parser.add_argument(
        "--limit", type=int, default=500, help="Maximum garments to select."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for garment selection."
    )
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be greater than zero.")

    metadata_path = PROJECT_ROOT / args.metadata
    output_path = PROJECT_ROOT / args.output
    if metadata_path.resolve() == output_path.resolve():
        parser.error("--output must be different from --metadata.")

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata, list):
        parser.error("Metadata must contain a JSON list.")

    catalog = select_shop_items(metadata, args.limit, args.seed)
    if not catalog:
        parser.error("No shop crops with labeled garment identities were found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(catalog, file, indent=2)
        file.write("\n")
    print(f"Selected {len(catalog)} shop garments.")
    print(f"Catalog metadata written to {output_path}")


if __name__ == "__main__":
    main()

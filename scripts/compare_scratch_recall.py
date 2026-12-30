"""Recount scratch ViT hits and compare searches on a frozen unfiltered split."""

import argparse
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_retrieval import (
    gallery_entry_key, garment_identity, select_evaluation_subset,
)
from src.config import VIT_MODEL_NAME


def recount(report, queries, gallery):
    """Check the ranked crops against the dataset labels before comparing hit rates."""
    if report["model"] != VIT_MODEL_NAME or report["embedding_size"] != 256:
        raise ValueError("Expected a 256-dimensional scratch ViT.")
    if report["category_filter"] or report["skipped_queries"] or report["skipped_gallery_items"]:
        raise ValueError("Use unfiltered reports with every crop embedded.")
    if report["query_count"] != len(queries) or report["gallery_count"] != len(gallery):
        raise ValueError("Report dimensions differ from the frozen benchmark.")
    valid = {gallery_entry_key(item) for item in gallery}
    hits = {1: set(), 5: set(), 10: set()}
    for index, (query, result) in enumerate(zip(queries, report["queries"], strict=True)):
        for field in ("query_image_id", "bbox", "pair_id", "style"):
            if result[field] != query[field]:
                raise ValueError(f"Query {index} differs from the frozen crop or identity.")
        ranking = result["top_results"]
        keys = {gallery_entry_key(item) for item in ranking}
        if len(keys) != 10 or len(ranking) != 10 or not keys <= valid:
            raise ValueError(f"Query {index} needs ten distinct crops from the frozen gallery.")
        identity = garment_identity(query)
        for rank, item in enumerate(ranking, 1):
            if identity == garment_identity(item):
                for k in hits:
                    if rank <= k:
                        hits[k].add(index)
                break
    for k, indexes in hits.items():
        if not math.isclose(len(indexes) / len(queries), report[f"recall_at_{k}"]):
            raise ValueError(f"Reported Recall@{k} disagrees with the ranked results.")
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Put the baseline first.")
    parser.add_argument("--inputs", type=Path, default=ROOT /
                        "data/processed/retrieval_benchmark_500q_5000g/frozen_inputs/development")
    args = parser.parse_args()
    queries, gallery = select_evaluation_subset(
        json.loads((args.inputs / "val_query.json").read_text()),
        json.loads((args.inputs / "val_gallery.json").read_text()),
        500, 5000
    )
    if (len(queries), len(gallery)) != (500, 5000):
        parser.error("Expected 500 queries and 5000 gallery crops.")
    baseline = None
    for path in args.reports:
        hits = recount(json.loads(path.read_text()), queries, gallery)
        print(path.name)
        for k, indexes in hits.items():
            print(f"  Recall@{k}: {len(indexes)}/500 ({len(indexes)/500:.1%})")
        if baseline is None:
            baseline = hits[5]
        else:
            print(f"  Top-five searches gained: {len(hits[5] - baseline)}, lost: {len(baseline - hits[5])}")


if __name__ == "__main__":
    main()

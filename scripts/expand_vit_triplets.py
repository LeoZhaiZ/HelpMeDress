"""Expand a scratch ViT pilot with training triplets whose crops are local."""

import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("anchor", "positive", "negative")


def paths(row):
    return tuple(row[role]["image_path"] for role in ROLES)


def is_local(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    # macOS marks cloud placeholders with SF_DATALESS.
    return info.st_size > 0 and not getattr(info, "st_flags", 0) & 0x40000000


def expand(source, previous, tuning, limit, seed):
    """Keep complete triplets in source order and sample only the added rows."""
    held_out = {row[role]["item_group_id"] for row in tuning for role in ROLES}
    required = {paths(row) for row in previous}
    if len(required) != len(previous) or limit < len(previous):
        raise ValueError("Use a unique pilot and a limit at least as large as the pilot.")
    available = {p for p in {p for row in source for p in paths(row)} if is_local(ROOT / p)}
    selected = []
    extra = []
    seen = set()
    for index, row in enumerate(source):
        key = paths(row)
        if key in seen or not available.issuperset(key):
            continue
        if any(row[role]["item_group_id"] in held_out for role in ROLES):
            raise ValueError("A training garment also appears in tuning.")
        seen.add(key)
        if key in required:
            selected.append(index)
        else:
            extra.append(index)
    if len(selected) != len(required):
        raise ValueError("The local training pool is missing a pilot triplet.")
    if limit > len(seen):
        raise ValueError(f"Only {len(seen)} distinct local triplets available.")
    selected.extend(random.Random(seed).sample(extra, limit - len(selected)))
    return [source[index] for index in sorted(selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "previous", "tuning", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = expand(
        json.loads(args.source.read_text()), json.loads(args.previous.read_text()),
        json.loads(args.tuning.read_text()), args.limit, args.seed,
    )
    with args.output.open("x") as output:
        json.dump(rows, output, separators=(",", ":"))
    print(f"Wrote {len(rows)} triplets to {args.output}")


if __name__ == "__main__":
    main()

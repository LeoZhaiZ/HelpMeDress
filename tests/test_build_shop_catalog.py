import unittest

from scripts.build_shop_catalog import select_shop_items


def item(item_id, source, group, split="train"):
    return {
        "id": item_id,
        "source_domain": source,
        "item_group_id": group,
        "split": split
    }


class BuildShopCatalogTests(unittest.TestCase):
    def test_keeps_one_labeled_shop_crop_per_garment_within_each_split(self):
        metadata = [
            item("user", "user", "garment-a"),
            item("shop-a", "shop", "garment-a"),
            item("shop-a-second-angle", "shop", "garment-a"),
            item("shop-b", "shop", "garment-b"),
            item("unknown", "shop", None),
            item("validation-shop", "shop", "garment-a", split="validation")
        ]

        catalog = select_shop_items(metadata, limit=10, seed=42)

        self.assertEqual(
            {entry["id"] for entry in catalog},
            {"shop-a", "shop-b", "validation-shop"}
        )

    def test_smaller_limit_keeps_the_start_of_the_same_seeded_selection(self):
        metadata = [item(str(i), "shop", f"garment-{i}") for i in range(10)]
        catalog = select_shop_items(metadata, limit=5, seed=42)

        self.assertEqual(len(catalog), 5)
        self.assertEqual(catalog[:3], select_shop_items(metadata, limit=3, seed=42))

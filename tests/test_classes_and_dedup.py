"""Unit tests for canonical class mapping, dHash dedup clustering, and group splits."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rice_perception.data.classes import SHARED_CLASSES, map_to_shared_class, normalize_label_name
from rice_perception.data.dedup import (
    SampleRecord,
    cluster_near_duplicates,
    compute_dhash,
    hamming_distance,
    stratified_group_split,
)


class TestClassMappingAndDedup(unittest.TestCase):
    def test_shared_class_aliases(self) -> None:
        self.assertEqual(len(SHARED_CLASSES), 4)
        self.assertEqual(map_to_shared_class("Bacterialblight"), "bacterial_leaf_blight")
        self.assertEqual(map_to_shared_class("bacterial_leaf_blight"), "bacterial_leaf_blight")
        self.assertEqual(map_to_shared_class("Leaf Blast"), "blast")
        self.assertEqual(map_to_shared_class("Brownspot"), "brown_spot")
        self.assertEqual(map_to_shared_class("Tungro"), "tungro")
        self.assertIsNone(map_to_shared_class("normal"))
        self.assertIsNone(map_to_shared_class("dead_heart"))
        self.assertEqual(normalize_label_name("Dead-Heart  Leaf"), "dead_heart_leaf")

    def test_dhash_clusters_near_duplicates(self) -> None:
        # Two nearly identical gradient images vs. an inverted gradient image.
        x = np.linspace(0, 255, 64, dtype=np.uint8)
        grad = np.tile(x, (64, 1))
        img_a = Image.fromarray(np.stack([grad, grad, grad], axis=-1), mode="RGB")
        img_b = Image.fromarray(
            np.clip(np.stack([grad, grad, grad], axis=-1).astype(np.int16) + 5, 0, 255).astype(np.uint8),
            mode="RGB",
        )
        inv = 255 - grad
        img_c = Image.fromarray(np.stack([inv, inv, inv], axis=-1), mode="RGB")

        h_a, h_b, h_c = compute_dhash(img_a), compute_dhash(img_b), compute_dhash(img_c)
        self.assertLessEqual(hamming_distance(h_a, h_b), 2)
        self.assertGreater(hamming_distance(h_a, h_c), 20)

        clusters = cluster_near_duplicates([h_a, h_b, h_c], max_hamming_distance=6)
        self.assertEqual(clusters[0], clusters[1])
        self.assertNotEqual(clusters[0], clusters[2])

    def test_stratified_group_split_zero_leakage(self) -> None:
        records: list[SampleRecord] = []
        for cls_id, cls_name in enumerate(SHARED_CLASSES):
            for g in range(10):
                gid = f"g_{cls_id}_{g}"
                for copy_idx in range(3):
                    records.append(
                        SampleRecord(
                            image_path=f"{cls_name}_{g}_{copy_idx}.jpg",
                            label=cls_name,
                            label_id=cls_id,
                            source="sethy",
                            group_id=gid,
                        )
                    )

        splits = stratified_group_split(records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
        train_groups = {r.group_id for r in splits["train"]}
        val_groups = {r.group_id for r in splits["val"]}
        test_groups = {r.group_id for r in splits["test"]}

        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))
        self.assertEqual(sum(len(v) for v in splits.values()), len(records))

    def test_prepare_splits_cli_end_to_end(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "splits"
            for folder in ("Bacterialblight", "Blast", "Brownspot", "Tungro", "normal"):
                (raw_dir / folder).mkdir(parents=True)
                for i in range(6):
                    arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                    Image.fromarray(arr, mode="RGB").save(raw_dir / folder / f"img_{i}.png")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "prepare_splits.py"),
                    "--dataset",
                    "sethy",
                    "--input-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(out_dir),
                    "--shared-only",
                    "--seed",
                    "42",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out_dir / "train.csv").exists())
            self.assertTrue((out_dir / "val.csv").exists())
            self.assertTrue((out_dir / "test.csv").exists())
            self.assertTrue((out_dir / "split_summary.json").exists())


if __name__ == "__main__":
    unittest.main()

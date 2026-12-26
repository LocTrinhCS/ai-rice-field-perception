"""Perceptual near-duplicate grouping (dHash) and leakage-free stratified group splits.

Multiple 300x300 lesion patches in Sethy et al. (2020) may be cropped from the same
original leaf photograph. Grouping near-duplicates prior to splitting prevents
source-photo leakage between train, validation, and test sets.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SampleRecord:
    """Single image entry prior to split assignment."""

    image_path: str
    label: str
    label_id: int
    source: str
    group_id: str = ""


def compute_dhash(image: Image.Image | str | Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for an image.

    Adjacent horizontal grayscale pixels are compared on a (hash_size + 1) x hash_size
    resized grid, producing a compact perceptual fingerprint invariant to small
    compression and brightness changes.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    else:
        gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)

    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the Hamming distance between two integer hashes."""
    return (hash_a ^ hash_b).bit_count()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_near_duplicates(
    hashes: Sequence[int],
    max_hamming_distance: int = 6,
) -> list[int]:
    """Cluster items whose dHash Hamming distance <= max_hamming_distance.

    Returns a list of contiguous cluster IDs aligned with `hashes`.
    """
    n = len(hashes)
    uf = _UnionFind(n)

    # Exact-hash bucketing collapses identical images in O(n) before pairwise check on unique hashes.
    unique_hashes: list[int] = []
    first_index: dict[int, int] = {}
    for idx, h in enumerate(hashes):
        if h in first_index:
            uf.union(first_index[h], idx)
        else:
            first_index[h] = idx
            unique_hashes.append(h)

    if max_hamming_distance > 0:
        m = len(unique_hashes)
        for i in range(m):
            hi = unique_hashes[i]
            idx_i = first_index[hi]
            for j in range(i + 1, m):
                hj = unique_hashes[j]
                if hamming_distance(hi, hj) <= max_hamming_distance:
                    uf.union(idx_i, first_index[hj])

    root_to_cluster: dict[int, int] = {}
    cluster_ids: list[int] = []
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(root_to_cluster)
        cluster_ids.append(root_to_cluster[root])
    return cluster_ids


def stratified_group_split(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Assign entire near-duplicate groups to train/val/test while balancing class ratios.

    Guarantees that no `group_id` appears in more than one split.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        gid = rec.group_id or rec.image_path
        groups[gid].append(rec)

    # Stratify groups by their majority class label.
    groups_by_class: dict[int, list[tuple[str, list[SampleRecord]]]] = defaultdict(list)
    for gid, items in groups.items():
        class_counts: dict[int, int] = defaultdict(int)
        for item in items:
            class_counts[item.label_id] += 1
        majority_class = max(class_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        groups_by_class[majority_class].append((gid, items))

    rng = random.Random(seed)
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}

    for label_id in sorted(groups_by_class):
        class_groups = groups_by_class[label_id]
        # Deterministic shuffle, then sort largest-first within randomized tie-breaks.
        rng.shuffle(class_groups)
        total_items = sum(len(items) for _, items in class_groups)
        targets = {
            "train": total_items * train_ratio,
            "val": total_items * val_ratio,
            "test": total_items * test_ratio,
        }
        assigned_counts = {"train": 0, "val": 0, "test": 0}

        for _, items in class_groups:
            # Pick the split with the largest remaining fractional deficit.
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - assigned_counts[s]) / max(targets[s], 1e-6),
            )
            splits[best_split].extend(items)
            assigned_counts[best_split] += len(items)

    return splits

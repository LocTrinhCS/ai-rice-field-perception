#!/usr/bin/env python3
"""Prepare near-duplicate-grouped, stratified train/val/test CSV manifests.

Example:
    python scripts/prepare_splits.py \
        --dataset sethy \
        --input-dir data/raw/sethy \
        --output-dir data/splits/sethy \
        --shared-only \
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rice_perception.data.classes import (
    SHARED_CLASS_TO_ID,
    map_to_shared_class,
    normalize_label_name,
)
from rice_perception.data.dedup import (
    SampleRecord,
    cluster_near_duplicates,
    compute_dhash,
    stratified_group_split,
)
from rice_perception.utils import save_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_image_folders(
    input_dir: Path,
    dataset_name: str,
    shared_only: bool,
) -> tuple[list[SampleRecord], dict[str, int]]:
    """Scan class subdirectories and return raw SampleRecords plus class-to-id mapping."""
    class_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found under {input_dir}")

    if shared_only:
        class_to_id = dict(SHARED_CLASS_TO_ID)
    else:
        norm_names = sorted({normalize_label_name(d.name) for d in class_dirs})
        class_to_id = {name: idx for idx, name in enumerate(norm_names)}

    records: list[SampleRecord] = []
    for class_dir in class_dirs:
        if shared_only:
            mapped = map_to_shared_class(class_dir.name)
            if mapped is None:
                continue
            label = mapped
        else:
            label = normalize_label_name(class_dir.name)

        label_id = class_to_id[label]
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(
                    SampleRecord(
                        image_path=str(img_path),
                        label=label,
                        label_id=label_id,
                        source=dataset_name,
                    )
                )
    return records, class_to_id


def write_manifest_csv(records: list[SampleRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "label", "label_id", "group_id", "source"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "image_path": rec.image_path,
                    "label": rec.label,
                    "label_id": rec.label_id,
                    "group_id": rec.group_id,
                    "source": rec.source,
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build duplicate-safe dataset splits.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset tag (e.g., sethy, paddy_doctor)")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with one folder per class")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for CSV manifests")
    parser.add_argument(
        "--shared-only",
        action="store_true",
        help="Keep only the 4 shared cross-domain rice disease classes",
    )
    parser.add_argument("--max-hamming", type=int, default=6, help="Max dHash Hamming distance for grouping")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_records, class_to_id = scan_image_folders(args.input_dir, args.dataset, args.shared_only)
    if not raw_records:
        raise RuntimeError(f"No matching images found in {args.input_dir}")

    hashes = [compute_dhash(rec.image_path) for rec in raw_records]
    cluster_ids = cluster_near_duplicates(hashes, max_hamming_distance=args.max_hamming)
    grouped_records = [
        SampleRecord(
            image_path=rec.image_path,
            label=rec.label,
            label_id=rec.label_id,
            source=rec.source,
            group_id=f"{args.dataset}_g{cid:06d}",
        )
        for rec, cid in zip(raw_records, cluster_ids)
    ]

    splits = stratified_group_split(
        grouped_records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for split_name, items in splits.items():
        write_manifest_csv(items, args.output_dir / f"{split_name}.csv")

    summary = {
        "dataset": args.dataset,
        "shared_only": args.shared_only,
        "seed": args.seed,
        "max_hamming": args.max_hamming,
        "num_images": len(grouped_records),
        "num_unique_groups": len(set(cluster_ids)),
        "class_to_id": class_to_id,
        "split_counts": {name: len(items) for name, items in splits.items()},
    }
    save_json(summary, args.output_dir / "split_summary.json")
    print(f"Wrote splits to {args.output_dir}: {summary['split_counts']} ({summary['num_unique_groups']} groups)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

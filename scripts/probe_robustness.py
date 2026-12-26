#!/usr/bin/env python3
"""Run scouting-robot field-condition robustness probes (motion blur, low light, occlusion).

Example:
    python scripts/probe_robustness.py \
        --config configs/domain_shift_resnet34.yaml \
        --checkpoint runs/domain_shift_resnet34/seed_42/best.pt \
        --eval-manifest data/splits/paddy_doctor_4class/test.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch.nn as nn

from rice_perception.data.dataset import ManifestDataset, build_dataloader
from rice_perception.data.transforms import build_transforms
from rice_perception.models.factory import create_model
from rice_perception.train.engine import evaluate_loader
from rice_perception.utils import get_device, load_checkpoint, load_config, save_json

DEFAULT_CORRUPTIONS = ("motion_blur", "low_light", "partial_occlusion")
DEFAULT_SEVERITIES = (1, 2, 3, 4, 5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate model robustness under field corruptions.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--corruptions", nargs="+", default=list(DEFAULT_CORRUPTIONS))
    parser.add_argument("--severities", type=int, nargs="+", default=list(DEFAULT_SEVERITIES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device)
    data_cfg = config["data"]
    model_cfg = config["model"]
    image_size = int(data_cfg.get("image_size", 224))
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 4))

    model = create_model(
        name=str(model_cfg["name"]),
        num_classes=int(model_cfg["num_classes"]),
        pretrained=False,
        drop_rate=float(model_cfg.get("drop_rate", 0.0)),
    )
    load_checkpoint(args.checkpoint, model)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Clean baseline first.
    clean_tf = build_transforms(image_size=image_size, split="test")
    clean_ds = ManifestDataset(args.eval_manifest, transform=clean_tf)
    clean_loader = build_dataloader(clean_ds, batch_size=batch_size, num_workers=num_workers)
    clean_metrics = evaluate_loader(
        model, clean_loader, criterion, device, class_names=clean_ds.ordered_class_names, num_classes=int(model_cfg["num_classes"])
    )

    sweep: dict[str, dict[str, Any]] = {}
    for corruption in args.corruptions:
        sweep[corruption] = {}
        for severity in args.severities:
            tf = build_transforms(
                image_size=image_size, split="test", corruption=corruption, severity=severity
            )
            ds = ManifestDataset(args.eval_manifest, transform=tf)
            loader = build_dataloader(ds, batch_size=batch_size, num_workers=num_workers)
            m = evaluate_loader(
                model, loader, criterion, device, class_names=ds.ordered_class_names, num_classes=int(model_cfg["num_classes"])
            )
            sweep[corruption][f"s{severity}"] = {
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "accuracy": m["accuracy"],
                "macro_f1_drop_vs_clean": clean_metrics["macro_f1"] - m["macro_f1"],
            }
            print(f"[{corruption} s={severity}] macro_f1={m['macro_f1']:.4f} (drop={clean_metrics['macro_f1'] - m['macro_f1']:+.4f})")

    report = {
        "model": model_cfg["name"],
        "checkpoint": str(args.checkpoint),
        "eval_manifest": str(args.eval_manifest),
        "clean": clean_metrics,
        "robustness": sweep,
    }
    out_path = args.output or (args.checkpoint.parent / f"robustness_{args.eval_manifest.stem}.json")
    save_json(report, out_path)
    print(f"Saved robustness sweep to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

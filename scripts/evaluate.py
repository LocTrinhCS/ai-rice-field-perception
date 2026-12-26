#!/usr/bin/env python3
"""Evaluate a trained checkpoint on any manifest and benchmark inference latency.

Example:
    python scripts/evaluate.py \
        --config configs/domain_shift_resnet34.yaml \
        --checkpoint runs/domain_shift_resnet34/seed_42/best.pt \
        --eval-manifest data/splits/paddy_doctor_4class/test.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch.nn as nn

from rice_perception.data.dataset import ManifestDataset, build_dataloader
from rice_perception.data.transforms import build_transforms
from rice_perception.eval.timing import benchmark_inference
from rice_perception.models.factory import count_parameters, create_model
from rice_perception.train.engine import evaluate_loader
from rice_perception.utils import get_device, load_checkpoint, load_config, save_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint and benchmark latency.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Path to write JSON evaluation report")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-timing", action="store_true")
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

    eval_tf = build_transforms(image_size=image_size, split="test")
    eval_ds = ManifestDataset(args.eval_manifest, transform=eval_tf)
    eval_loader = build_dataloader(eval_ds, batch_size=batch_size, num_workers=num_workers)

    metrics = evaluate_loader(
        model=model,
        dataloader=eval_loader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        class_names=eval_ds.ordered_class_names,
        num_classes=int(model_cfg["num_classes"]),
    )

    report = {
        "model": model_cfg["name"],
        "checkpoint": str(args.checkpoint),
        "eval_manifest": str(args.eval_manifest),
        "parameters": count_parameters(model),
        "metrics": metrics,
    }
    if not args.skip_timing:
        report["timing_bs1"] = benchmark_inference(model, device=device, image_size=image_size, batch_size=1)
        report["timing_bs16"] = benchmark_inference(model, device=device, image_size=image_size, batch_size=16)

    out_path = args.output or (args.checkpoint.parent / f"eval_{args.eval_manifest.stem}.json")
    save_json(report, out_path)
    print(
        f"Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f} | "
        f"Acc={metrics['accuracy']:.4f} | Saved -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

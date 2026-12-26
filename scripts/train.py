#!/usr/bin/env python3
"""Multi-seed training CLI driven by committed YAML experiment configs.

Example:
    python scripts/train.py --config configs/domain_shift_resnet34.yaml
    python scripts/train.py --config configs/domain_shift_strong_aug.yaml --model deit_small_patch16_224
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
from rice_perception.eval.metrics import aggregate_seed_results, compute_domain_drop
from rice_perception.models.factory import count_parameters, create_model
from rice_perception.train.engine import evaluate_loader, fit_model
from rice_perception.utils import get_device, load_checkpoint, load_config, save_json, set_seed


def run_single_seed(config: dict[str, Any], seed: int, device_str: str | None) -> dict[str, Any]:
    set_seed(seed)
    device = get_device(device_str)

    data_cfg = config["data"]
    model_cfg = config["model"]
    image_size = int(data_cfg.get("image_size", 224))
    augmentation = str(data_cfg.get("augmentation", "standard"))
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 4))

    train_tf = build_transforms(image_size=image_size, split="train", augmentation=augmentation)
    eval_tf = build_transforms(image_size=image_size, split="val")

    train_ds = ManifestDataset(data_cfg["train_manifest"], transform=train_tf)
    val_ds = ManifestDataset(data_cfg["val_manifest"], transform=eval_tf)
    class_names = train_ds.ordered_class_names

    train_loader = build_dataloader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True
    )
    val_loader = build_dataloader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model = create_model(
        name=str(model_cfg["name"]),
        num_classes=int(model_cfg["num_classes"]),
        pretrained=bool(model_cfg.get("pretrained", True)),
        drop_rate=float(model_cfg.get("drop_rate", 0.0)),
    )
    param_counts = count_parameters(model)

    run_dir = Path(config["output_dir"]) / f"seed_{seed}"
    fit_summary = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        run_dir=run_dir,
        seed=seed,
        class_names=class_names,
    )

    # Reload best checkpoint for final test / target-domain evaluation.
    load_checkpoint(fit_summary["best_checkpoint"], model)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    result: dict[str, Any] = {
        "seed": seed,
        "model": model_cfg["name"],
        "parameters": param_counts,
        "fit": fit_summary,
    }

    if data_cfg.get("test_manifest") and Path(data_cfg["test_manifest"]).exists():
        test_ds = ManifestDataset(data_cfg["test_manifest"], transform=eval_tf)
        test_loader = build_dataloader(test_ds, batch_size=batch_size, num_workers=num_workers)
        result["source_test"] = evaluate_loader(
            model, test_loader, criterion, device, class_names=class_names, num_classes=int(model_cfg["num_classes"])
        )

    if data_cfg.get("target_manifest") and Path(data_cfg["target_manifest"]).exists():
        target_ds = ManifestDataset(data_cfg["target_manifest"], transform=eval_tf)
        target_loader = build_dataloader(target_ds, batch_size=batch_size, num_workers=num_workers)
        result["target_test"] = evaluate_loader(
            model, target_loader, criterion, device, class_names=class_names, num_classes=int(model_cfg["num_classes"])
        )
        if "source_test" in result:
            result["domain_drop"] = compute_domain_drop(result["source_test"], result["target_test"])

    save_json(result, run_dir / "metrics.json")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a model from a YAML experiment config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="Optional backbone override")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override config seeds")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--device", type=str, default=None, help="Force device (cuda, mps, cpu)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model is not None:
        config["model"]["name"] = args.model
        config["output_dir"] = f"{config['output_dir']}_{args.model}"
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    seeds = args.seeds if args.seeds is not None else list(config.get("seeds", [42]))

    seed_results = [run_single_seed(config, int(seed), args.device) for seed in seeds]

    summary: dict[str, Any] = {
        "experiment_name": config.get("experiment_name"),
        "model": config["model"]["name"],
        "seeds": seeds,
    }
    if all("source_test" in r for r in seed_results):
        summary["source_test_summary"] = aggregate_seed_results([r["source_test"] for r in seed_results])
    if all("target_test" in r for r in seed_results):
        summary["target_test_summary"] = aggregate_seed_results([r["target_test"] for r in seed_results])
    if all("domain_drop" in r for r in seed_results):
        summary["domain_drop_summary"] = aggregate_seed_results(
            [r["domain_drop"] for r in seed_results],
            keys=("macro_f1_drop", "macro_f1_relative_drop", "accuracy_drop"),
        )

    out_path = Path(config["output_dir"]) / "summary.json"
    save_json(summary, out_path)
    print(f"Saved multi-seed summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

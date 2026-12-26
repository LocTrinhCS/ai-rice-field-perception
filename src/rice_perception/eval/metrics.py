"""Pure-NumPy classification metrics for reproduction and cross-domain evaluation.

Reports all measures specified in the research proposal:
- Macro-F1 (primary metric)
- Weighted-F1 (for direct comparison with Paddy Doctor published 97.50% F1)
- Accuracy, per-class recall, per-class F1, per-class support, confusion matrix
- Source-to-target domain drop (delta Macro-F1)
- Multi-seed mean ± std aggregation and H1 seed-level support check
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute an (num_classes, num_classes) confusion matrix [true, pred]."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute macro-F1, weighted-F1, accuracy, per-class recall/F1, and confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if num_classes is None:
        if class_names is not None:
            num_classes = len(class_names)
        else:
            num_classes = int(max(yt.max(initial=0), yp.max(initial=0))) + 1

    names = (
        list(class_names)
        if class_names is not None
        else [f"class_{i}" for i in range(num_classes)]
    )
    cm = compute_confusion_matrix(yt, yp, num_classes)
    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    macro_f1 = float(np.mean(f1)) if num_classes > 0 else 0.0
    weighted_f1 = float(np.sum(f1 * support) / total) if total > 0 else 0.0
    macro_recall = float(np.mean(recall)) if num_classes > 0 else 0.0

    return {
        "num_samples": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_recall": macro_recall,
        "per_class_recall": {names[i]: float(recall[i]) for i in range(num_classes)},
        "per_class_f1": {names[i]: float(f1[i]) for i in range(num_classes)},
        "per_class_support": {names[i]: int(support[i]) for i in range(num_classes)},
        "confusion_matrix": cm.tolist(),
    }


def compute_domain_drop(
    source_metrics: dict[str, Any],
    target_metrics: dict[str, Any],
) -> dict[str, float]:
    """Compute absolute and relative performance drops from source (close-up) to target (field)."""
    src_macro = float(source_metrics["macro_f1"])
    tgt_macro = float(target_metrics["macro_f1"])
    src_acc = float(source_metrics["accuracy"])
    tgt_acc = float(target_metrics["accuracy"])

    abs_drop_macro_f1 = src_macro - tgt_macro
    rel_drop_macro_f1 = (abs_drop_macro_f1 / src_macro) if src_macro > 0 else 0.0
    return {
        "source_macro_f1": src_macro,
        "target_macro_f1": tgt_macro,
        "macro_f1_drop": abs_drop_macro_f1,
        "macro_f1_relative_drop": rel_drop_macro_f1,
        "accuracy_drop": src_acc - tgt_acc,
    }


def aggregate_seed_results(
    seed_metrics: Sequence[dict[str, Any]],
    keys: Sequence[str] = ("macro_f1", "weighted_f1", "accuracy"),
) -> dict[str, dict[str, float]]:
    """Aggregate scalar metrics across random seeds as mean and sample std (ddof=1 when n>1)."""
    if not seed_metrics:
        return {}
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(m[key]) for m in seed_metrics if key in m]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        ddof = 1 if arr.size > 1 else 0
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=ddof)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n": int(arr.size),
        }
    return summary


def check_h1_across_seeds(
    cnn_drops_by_seed: dict[int, float],
    vit_drops_by_seed: dict[int, float],
) -> dict[str, Any]:
    """Check Hypothesis H1: ViT macro-F1 drop < CNN macro-F1 drop in every matched seed."""
    shared_seeds = sorted(set(cnn_drops_by_seed).intersection(vit_drops_by_seed))
    if not shared_seeds:
        raise ValueError("No overlapping seeds between CNN and ViT runs.")
    per_seed = {
        seed: {
            "cnn_drop": float(cnn_drops_by_seed[seed]),
            "vit_drop": float(vit_drops_by_seed[seed]),
            "vit_better": bool(vit_drops_by_seed[seed] < cnn_drops_by_seed[seed]),
        }
        for seed in shared_seeds
    }
    return {
        "h1_supported": all(item["vit_better"] for item in per_seed.values()),
        "per_seed": per_seed,
    }

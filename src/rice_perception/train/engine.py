"""Device-agnostic, reproducible PyTorch training and evaluation engine.

Follows PyTorch best practices:
- Explicit model.train() / model.eval() transitions
- optimizer.zero_grad(set_to_none=True)
- Optional CUDA mixed precision (AMP + GradScaler) with gradient clipping
- @torch.no_grad() evaluation returning full macro/weighted F1 and confusion matrices
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rice_perception.eval.metrics import compute_classification_metrics
from rice_perception.utils import save_checkpoint


def build_optimizer_and_scheduler(
    model: nn.Module,
    training_cfg: dict[str, Any],
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    """Create optimizer and optional LR scheduler from config."""
    opt_name = str(training_cfg.get("optimizer", "adamw")).lower()
    lr = float(training_cfg.get("lr", 1e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-2))

    if opt_name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    elif opt_name == "sgd":
        momentum = float(training_cfg.get("momentum", 0.9))
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name!r}")

    sched_name = str(training_cfg.get("scheduler", "cosine")).lower()
    epochs = int(training_cfg.get("epochs", 20))
    if sched_name == "cosine":
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        )
    elif sched_name in ("none", ""):
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {sched_name!r}")

    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip_norm: float | None = 1.0,
) -> float:
    """Run a single training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Evaluate a model over a DataLoader and return loss + classification metrics."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)
        preds = logits.argmax(dim=1)

        total_loss += float(loss.item())
        num_batches += 1
        all_targets.extend(targets.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    metrics = compute_classification_metrics(
        y_true=all_targets,
        y_pred=all_preds,
        class_names=class_names,
        num_classes=num_classes,
    )
    metrics["loss"] = total_loss / max(1, num_batches)
    return metrics


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    seed: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Full training loop with best-macro-F1 checkpoint selection."""
    training_cfg = config.get("training", {})
    epochs = int(training_cfg.get("epochs", 20))
    grad_clip_norm = training_cfg.get("grad_clip_norm", 1.0)
    use_amp = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    num_classes = int(config.get("model", {}).get("num_classes", 4))

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(model, training_cfg)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history: list[dict[str, Any]] = []
    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_ckpt_path = run_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            grad_clip_norm=grad_clip_norm,
        )
        val_metrics = evaluate_loader(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            class_names=class_names,
            num_classes=num_classes,
        )
        if scheduler is not None:
            scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_record)
        print(
            f"[seed={seed}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=val_metrics,
                config=config,
                seed=seed,
            )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }

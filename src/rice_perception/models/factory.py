"""Parameter-matched CNN and Vision Transformer backbone factory (via timm).

Matched comparison pairs from the research proposal:
- Pair 1 (~22M params, required): resnet34 (CNN) vs. deit_small_patch16_224 (ViT)
- Pair 2 (~28M params, extended): convnext_tiny (Modern CNN) vs. swin_tiny_patch4_window7_224 (Hierarchical ViT)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    timm_name: str
    family: str  # "cnn" or "transformer"
    pair_id: str
    approx_params_m: float


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "resnet34": ModelSpec(
        timm_name="resnet34",
        family="cnn",
        pair_id="pair1_22m",
        approx_params_m=21.8,
    ),
    "deit_small_patch16_224": ModelSpec(
        timm_name="deit_small_patch16_224",
        family="transformer",
        pair_id="pair1_22m",
        approx_params_m=22.0,
    ),
    "convnext_tiny": ModelSpec(
        timm_name="convnext_tiny",
        family="cnn",
        pair_id="pair2_28m",
        approx_params_m=28.6,
    ),
    "swin_tiny_patch4_window7_224": ModelSpec(
        timm_name="swin_tiny_patch4_window7_224",
        family="transformer",
        pair_id="pair2_28m",
        approx_params_m=28.3,
    ),
}

MATCHED_PAIRS: dict[str, tuple[str, str]] = {
    "pair1_22m": ("resnet34", "deit_small_patch16_224"),
    "pair2_28m": ("convnext_tiny", "swin_tiny_patch4_window7_224"),
}


def create_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.0,
) -> Any:
    """Instantiate a registered timm classification backbone with a fresh head."""
    import timm

    timm_name = MODEL_REGISTRY[name].timm_name if name in MODEL_REGISTRY else name
    return timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )


def count_parameters(model: Any) -> dict[str, int]:
    """Return total and trainable parameter counts for any nn.Module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}

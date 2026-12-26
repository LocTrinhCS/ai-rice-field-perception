"""Image preprocessing, augmentation pipelines, and field-robot robustness corruptions."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_motion_blur(image: Image.Image, severity: int = 3) -> Image.Image:
    """Simulate camera/robot motion blur using a horizontal directional convolution kernel.

    severity in {1, 2, 3, 4, 5} maps to kernel widths {3, 5, 9, 13, 17}.
    """
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    kernel_sizes = {1: 3, 2: 5, 3: 9, 4: 13, 5: 17}
    k = kernel_sizes[severity]

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    pad = k // 2
    padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    # Vectorized horizontal box blur via cumulative sum (O(H*W*C)).
    cumsum = np.cumsum(padded, axis=1)
    cumsum = np.concatenate([np.zeros((arr.shape[0], 1, 3), dtype=np.float32), cumsum], axis=1)
    blurred = (cumsum[:, k:, :] - cumsum[:, :-k, :]) / float(k)
    return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8), mode="RGB")


def apply_low_light(image: Image.Image, severity: int = 3) -> Image.Image:
    """Simulate overcast/dusk field illumination by attenuating brightness and adding mild sensor noise."""
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    brightness_factors = {1: 0.75, 2: 0.60, 3: 0.45, 4: 0.30, 5: 0.18}
    noise_stds = {1: 2.0, 2: 4.0, 3: 7.0, 4: 10.0, 5: 14.0}

    darkened = ImageEnhance.Brightness(image.convert("RGB")).enhance(brightness_factors[severity])
    arr = np.asarray(darkened, dtype=np.float32)
    rng = np.random.default_rng(1000 + severity)
    noise = rng.normal(0.0, noise_stds[severity], size=arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_partial_occlusion(image: Image.Image, severity: int = 3, seed: int = 0) -> Image.Image:
    """Simulate foliage/soil occlusion by masking a deterministic dark-green/soil patch."""
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    area_fractions = {1: 0.08, 2: 0.15, 3: 0.25, 4: 0.35, 5: 0.45}

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    frac = area_fractions[severity]
    side_scale = float(np.sqrt(frac))
    box_h = max(1, int(round(h * side_scale)))
    box_w = max(1, int(round(w * side_scale)))

    rng = np.random.default_rng(2000 + severity * 97 + seed)
    top = int(rng.integers(0, max(1, h - box_h + 1)))
    left = int(rng.integers(0, max(1, w - box_w + 1)))
    # Natural earthy/shadow fill color rather than pure black.
    arr[top : top + box_h, left : left + box_w, :] = np.array([38, 44, 30], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def apply_defocus_blur(image: Image.Image, severity: int = 3) -> Image.Image:
    """Optional Gaussian defocus blur helper."""
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    radii = {1: 0.8, 2: 1.5, 3: 2.5, 4: 3.5, 5: 5.0}
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radii[severity]))


CORRUPTION_REGISTRY: dict[str, Callable[[Image.Image, int], Image.Image]] = {
    "motion_blur": apply_motion_blur,
    "low_light": apply_low_light,
    "partial_occlusion": apply_partial_occlusion,
    "defocus_blur": apply_defocus_blur,
}


def build_transforms(
    image_size: int = 224,
    split: str = "train",
    augmentation: str = "standard",
    corruption: str | None = None,
    severity: int = 0,
):
    """Build torchvision transform pipeline for train or eval splits.

    Args:
        image_size: Target square resolution (default 224 for ResNet-34/DeiT-S/ConvNeXt-T/Swin-T).
        split: One of {"train", "val", "test"}.
        augmentation: "standard" (baseline flips + light jitter) or "strong" (RQ2 domain-shift aug).
        corruption: Optional corruption key from CORRUPTION_REGISTRY applied at eval time.
        severity: Corruption severity in 1..5 (used when corruption is set).
    """
    from torchvision import transforms

    ops: list = []

    if split == "train":
        if augmentation == "standard":
            ops.extend(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                ]
            )
        elif augmentation == "strong":
            ops.extend(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.55, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.2),
                    transforms.RandomRotation(degrees=20),
                    transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.25),
                ]
            )
        else:
            raise ValueError(f"Unknown augmentation mode: {augmentation!r}")
    else:
        resize_side = int(round(image_size * 256 / 224))
        ops.extend(
            [
                transforms.Resize(resize_side),
                transforms.CenterCrop(image_size),
            ]
        )
        if corruption is not None:
            if corruption not in CORRUPTION_REGISTRY:
                raise ValueError(
                    f"Unknown corruption {corruption!r}. Available: {sorted(CORRUPTION_REGISTRY)}"
                )
            fn = CORRUPTION_REGISTRY[corruption]
            ops.append(transforms.Lambda(lambda img, _fn=fn, _sev=severity: _fn(img, _sev)))

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    if split == "train" and augmentation == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))

    return transforms.Compose(ops)

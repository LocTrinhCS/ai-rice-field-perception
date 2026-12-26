"""Canonical class definitions and cross-dataset label mappings.

Maps directory/label variants from:
- Rice Leaf Disease Image Samples (Sethy et al., 2020)
- Paddy Doctor (Petchiammal et al., 2023)
onto the four shared rice disease classes used in cross-domain experiments.
"""

from __future__ import annotations

import re

SHARED_CLASSES: tuple[str, ...] = (
    "bacterial_leaf_blight",
    "blast",
    "brown_spot",
    "tungro",
)

SHARED_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SHARED_CLASSES)}
SHARED_ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(SHARED_CLASSES)}

# Known directory / CSV spelling variants across Sethy et al. and Paddy Doctor releases.
_SHARED_ALIASES: dict[str, str] = {
    # Bacterial leaf blight
    "bacterial_leaf_blight": "bacterial_leaf_blight",
    "bacterial_blight": "bacterial_leaf_blight",
    "bacterialblight": "bacterial_leaf_blight",
    "bacterialleafblight": "bacterial_leaf_blight",
    "blb": "bacterial_leaf_blight",
    # Blast
    "blast": "blast",
    "leaf_blast": "blast",
    "rice_blast": "blast",
    "paddy_blast": "blast",
    # Brown spot
    "brown_spot": "brown_spot",
    "brownspot": "brown_spot",
    "leaf_brown_spot": "brown_spot",
    # Tungro
    "tungro": "tungro",
    "rice_tungro": "tungro",
    "tungro_virus": "tungro",
}


def normalize_label_name(raw_name: str) -> str:
    """Normalize a raw folder or CSV class name into lowercase snake_case."""
    cleaned = raw_name.strip().lower()
    cleaned = re.sub(r"[\s\-]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def map_to_shared_class(raw_name: str) -> str | None:
    """Map a dataset-specific label onto one of the 4 shared classes, or None if excluded."""
    norm = normalize_label_name(raw_name)
    return _SHARED_ALIASES.get(norm)

"""Data pipeline modules: canonical classes, near-duplicate grouping, transforms, dataset."""

from .classes import (
    SHARED_CLASSES,
    SHARED_CLASS_TO_ID,
    normalize_label_name,
    map_to_shared_class,
)
from .dedup import compute_dhash, cluster_near_duplicates, stratified_group_split

__all__ = [
    "SHARED_CLASSES",
    "SHARED_CLASS_TO_ID",
    "normalize_label_name",
    "map_to_shared_class",
    "compute_dhash",
    "cluster_near_duplicates",
    "stratified_group_split",
]

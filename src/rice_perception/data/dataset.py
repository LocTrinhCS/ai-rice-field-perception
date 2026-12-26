"""PyTorch Dataset and DataLoader utilities backed by reproducible CSV manifests."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


class ManifestDataset(Dataset):
    """Image classification dataset loaded from a prepared CSV manifest.

    Expected CSV columns: image_path, label, label_id, group_id, source.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Any | None = None,
        root_dir: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.transform = transform
        self.samples: list[tuple[Path, int, str]] = []
        self.class_names: dict[int, str] = {}

        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = Path(row["image_path"])
                if self.root_dir is not None and not img_path.is_absolute():
                    img_path = self.root_dir / img_path
                label_id = int(row["label_id"])
                label_name = row["label"]
                self.samples.append((img_path, label_id, label_name))
                self.class_names[label_id] = label_name

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label_id, _ = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            from torchvision import transforms

            tensor = transforms.ToTensor()(rgb)
        return tensor, label_id

    @property
    def ordered_class_names(self) -> list[str]:
        return [self.class_names[i] for i in sorted(self.class_names)]


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool | None = None,
    drop_last: bool = False,
) -> DataLoader:
    """Build a performance-tuned DataLoader following PyTorch best practices."""
    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    use_persistent = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
        drop_last=drop_last and len(dataset) >= batch_size,
    )

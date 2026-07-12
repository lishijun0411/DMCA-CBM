from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConceptImageFolder(datasets.ImageFolder):
    """ImageFolder that optionally returns class-level concept targets."""

    def __init__(self, root, transform=None, class_concepts: Optional[np.ndarray] = None):
        super().__init__(root, transform=transform)
        self.class_concepts = class_concepts
        if class_concepts is not None and class_concepts.shape[0] != len(self.classes):
            raise ValueError(
                f"class-concept rows ({class_concepts.shape[0]}) do not match "
                f"dataset classes ({len(self.classes)}): {root}"
            )

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        if self.class_concepts is None:
            return image, target
        concept_target = torch.from_numpy(self.class_concepts[target]).float()
        return image, target, concept_target


def load_class_concepts(path: Optional[str]) -> Optional[np.ndarray]:
    if not path:
        return None
    matrix_path = Path(path)
    if not matrix_path.exists():
        raise FileNotFoundError(f"Class-concept matrix not found: {matrix_path}")
    matrix = np.load(matrix_path)
    if matrix.ndim != 2:
        raise ValueError("Class-concept matrix must have shape [num_classes, num_concepts].")
    return matrix.astype(np.float32, copy=False)


def build_transforms(image_size: int, train: bool, vertical_flip: bool = False):
    if train:
        operations = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                ratio=(0.75, 1.33),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
        ]
        if vertical_flip:
            operations.append(transforms.RandomVerticalFlip())
        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        return transforms.Compose(operations)

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_dataloaders(
    data_root: str,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    image_size: int = 224,
    class_concepts: Optional[np.ndarray] = None,
    vertical_flip: bool = False,
) -> Dict[str, DataLoader]:
    root = Path(data_root)
    loaders: Dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        split_root = root / split
        if not split_root.exists():
            if split == "test":
                continue
            raise FileNotFoundError(f"Prepared split not found: {split_root}")

        dataset = ConceptImageFolder(
            split_root,
            transform=build_transforms(image_size, train=(split == "train"), vertical_flip=vertical_flip),
            class_concepts=class_concepts,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size if split == "train" else eval_batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(split == "train"),
            persistent_workers=(num_workers > 0),
        )

    return loaders

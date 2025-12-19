"""
Utilities for preparing cat vs dog datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def _build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    train_tfms = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    eval_tfms = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(train_tfms), transforms.Compose(eval_tfms)


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    """
    Returns the deterministic transform used for validation/testing.
    """

    _, eval_tfms = _build_transforms(image_size=image_size)
    return eval_tfms


def create_dataloaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.2,
    seed: int = 42,
    image_size: int = 224,
) -> Tuple[DataLoader, Optional[DataLoader], list[str]]:
    """
    Creates train and validation dataloaders.

    Args:
        train_dir: Path pointing at a folder with subfolders for each class.
        val_dir: Path pointing at a held-out validation folder. When omitted, a
            split is created from the train directory.
        batch_size: Batch size for the loaders.
        num_workers: Number of workers for data loading.
        val_split: Fraction for validation if val_dir is None.
        seed: Random seed.
        image_size: Target size for the transforms.

    Returns:
        train_loader, val_loader, class_names
    """

    train_dir = Path(train_dir)
    val_dir = Path(val_dir) if val_dir else None
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory {train_dir} does not exist")
    if val_dir and not val_dir.exists():
        raise FileNotFoundError(f"Validation directory {val_dir} does not exist")

    augment_tfms, eval_tfms = _build_transforms(image_size=image_size)
    train_dataset = datasets.ImageFolder(str(train_dir), transform=augment_tfms)
    class_names = train_dataset.classes

    if val_dir:
        val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_tfms)
    else:
        val_len = int(len(train_dataset) * val_split)
        train_len = len(train_dataset) - val_len
        train_dataset, val_dataset = random_split(
            train_dataset,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(seed),
        )
        # random_split drops class labels, so re-wrap validation set with eval transforms
        val_dataset.dataset.transform = eval_tfms  # type: ignore[attr-defined]

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        if val_dataset
        else None
    )

    return train_loader, val_loader, class_names

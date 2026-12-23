"""FashionMNIST dataset loading, stratified splitting, and feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

FASHION_MNIST_CLASSES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def stratified_train_val_split(
    targets: torch.Tensor,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split sample indices into stratified train and validation subsets using pure PyTorch."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    generator = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    unique_classes = torch.unique(targets, sorted=True)
    for class_label in unique_classes:
        class_mask = targets == class_label
        class_indices = torch.nonzero(class_mask, as_tuple=False).squeeze(1)
        perm = torch.randperm(len(class_indices), generator=generator)
        shuffled = class_indices[perm]

        val_count = int(round(len(shuffled) * val_ratio))
        val_indices.extend(shuffled[:val_count].tolist())
        train_indices.extend(shuffled[val_count:].tolist())

    return train_indices, val_indices


def compute_train_stats(
    dataset: datasets.FashionMNIST,
    train_indices: list[int],
) -> tuple[float, float]:
    """Compute pixel mean and std in [0, 1] strictly on the training indices."""
    train_pixels = dataset.data[train_indices].float() / 255.0
    mean = float(train_pixels.mean().item())
    std = float(train_pixels.std().item())
    return mean, std


def build_transforms(
    mean: float,
    std: float,
    use_augmentation: bool = False,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train and evaluation image transforms."""
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,)),
        ]
    )

    if use_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.08, 0.08)),
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,)),
            ]
        )
    else:
        train_transform = eval_transform

    return train_transform, eval_transform


def get_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 64,
    val_ratio: float = 0.15,
    seed: int = 42,
    use_augmentation: bool = False,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Create train, validation, and test DataLoaders without data leakage."""
    data_path = Path(data_dir)

    base_dataset = datasets.FashionMNIST(
        root=str(data_path),
        train=True,
        download=False,
    )
    train_indices, val_indices = stratified_train_val_split(
        targets=base_dataset.targets,
        val_ratio=val_ratio,
        seed=seed,
    )
    mean, std = compute_train_stats(base_dataset, train_indices)

    train_transform, eval_transform = build_transforms(
        mean=mean,
        std=std,
        use_augmentation=use_augmentation,
    )

    # Separate dataset instances ensure validation never receives train augmentations.
    train_full = datasets.FashionMNIST(
        root=str(data_path),
        train=True,
        download=False,
        transform=train_transform,
    )
    val_full = datasets.FashionMNIST(
        root=str(data_path),
        train=True,
        download=False,
        transform=eval_transform,
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_path),
        train=False,
        download=False,
        transform=eval_transform,
    )

    train_subset = Subset(train_full, train_indices)
    val_subset = Subset(val_full, val_indices)

    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "mean": mean,
        "std": std,
        "class_names": FASHION_MNIST_CLASSES,
        "split_sizes": {
            "train": len(train_subset),
            "val": len(val_subset),
            "test": len(test_dataset),
        },
        "train_indices": train_indices,
        "val_indices": val_indices,
    }

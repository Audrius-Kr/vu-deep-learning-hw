"""Transformacijos ir ImageFolder pagalbinės funkcijos."""

from __future__ import annotations

from pathlib import Path

from torchvision import datasets, transforms

from config import IMAGE_SIZE


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tfms = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tfms, eval_tfms


def make_image_folder(root: Path, train: bool) -> datasets.ImageFolder:
    train_tfms, eval_tfms = build_transforms()
    return datasets.ImageFolder(str(root), transform=train_tfms if train else eval_tfms)


def class_indices_in_dataset(ds: datasets.ImageFolder) -> dict[str, int]:
    """Grąžina klasės vardą -> indeksą (ImageFolder tvarka)."""
    return ds.class_to_idx

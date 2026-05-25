from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.utils import resolve_path


def build_train_transform(image_size: int, mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transform(image_size: int, mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_plain_image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([transforms.Resize((image_size, image_size))])


def get_imagefolder_dataset(
    processed_dir: str | Path,
    split: str,
    image_size: int,
    mean: list[float],
    std: list[float],
    train: bool = False,
) -> datasets.ImageFolder:
    root = resolve_path(processed_dir) / split
    if not root.exists():
        raise FileNotFoundError(f"Processed split not found: {root}")
    transform = build_train_transform(image_size, mean, std) if train else build_eval_transform(image_size, mean, std)
    return datasets.ImageFolder(root=root, transform=transform)


def create_dataloaders(config: dict, train: bool = True) -> dict[str, DataLoader]:
    processed_dir = config["paths"]["processed_dir"]
    image_size = int(config["data"]["image_size"])
    mean = [float(v) for v in config["data"]["mean"]]
    std = [float(v) for v in config["data"]["std"]]

    loaders: dict[str, DataLoader] = {}
    if train:
        train_dataset = get_imagefolder_dataset(processed_dir, "train", image_size, mean, std, train=True)
        val_dataset = get_imagefolder_dataset(processed_dir, "val", image_size, mean, std, train=False)
        loaders["train"] = DataLoader(
            train_dataset,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=True,
            num_workers=int(config["training"]["num_workers"]),
            pin_memory=bool(config["training"]["pin_memory"]) and torch.cuda.is_available(),
        )
        loaders["val"] = DataLoader(
            val_dataset,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            num_workers=int(config["training"]["num_workers"]),
            pin_memory=bool(config["training"]["pin_memory"]) and torch.cuda.is_available(),
        )

    test_dataset = get_imagefolder_dataset(processed_dir, "test", image_size, mean, std, train=False)
    loaders["test"] = DataLoader(
        test_dataset,
        batch_size=int(config["evaluation"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["evaluation"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )
    return loaders


def single_image_tensor(image, image_size: int, mean: list[float], std: list[float]):
    transform = build_eval_transform(image_size, mean, std)
    return transform(image.convert("RGB")).unsqueeze(0)

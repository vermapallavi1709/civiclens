"""PyTorch dataset and augmentations (CLAUDE.md §8).

Training images get random, realistic changes (flip, small tilt, zoom, blur, light, shadow, rain,
noise, JPEG compression like WhatsApp) so the model learns the road problem, not the camera.
Validation and test images are only resized, centre-cropped and normalised.

Never used here: 90° rotations and vertical flips. Road photos have a fixed "up", and those
transforms change how cracks and road edges look.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

# How strong the random changes are. "medium" is the baseline; the others are an experiment.
_STRENGTH = {
    "light": {"p": 0.5, "scale": (0.8, 1.0), "rot": 5, "jpeg": (60, 95)},
    "medium": {"p": 1.0, "scale": (0.6, 1.0), "rot": 10, "jpeg": (35, 95)},
    "strong": {"p": 1.5, "scale": (0.45, 1.0), "rot": 10, "jpeg": (20, 90)},
}


def build_transforms(input_size: int, mean: Sequence[float], std: Sequence[float], train: bool,
                     strength: str = "medium") -> A.Compose:
    """Albumentations pipeline. ``train=False`` gives resize + centre crop + normalise only."""
    if not train:
        return A.Compose([
            A.SmallestMaxSize(max_size=input_size),
            A.CenterCrop(height=input_size, width=input_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    s = _STRENGTH[strength]

    def p(x: float) -> float:
        return min(1.0, x * s["p"])

    return A.Compose([
        A.RandomResizedCrop(size=(input_size, input_size), scale=s["scale"], ratio=(0.8, 1.25)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=s["rot"], border_mode=cv2.BORDER_REFLECT_101, p=p(0.3)),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 7))], p=p(0.2)),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=p(0.5)),
        A.RandomShadow(num_shadows_limit=(1, 2), p=p(0.15)),
        A.RandomRain(p=p(0.05)),
        A.GaussNoise(std_range=(0.02, 0.08), p=p(0.15)),
        A.ImageCompression(quality_range=s["jpeg"], p=p(0.4)),  # WhatsApp-style compression
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


class RoadDataset(Dataset):
    """Images from the master sheet with their labels as a float vector (one value per label)."""

    def __init__(self, df: pd.DataFrame, images_root: str | Path, label_keys: Sequence[str],
                 transform: A.Compose):
        self.paths = [Path(images_root) / p for p in df["filepath"]]
        self.ids = df["image_id"].tolist()
        self.targets = df[list(label_keys)].to_numpy(dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.paths[i])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"], torch.from_numpy(self.targets[i])


def cache_images(df: pd.DataFrame, src_root: str | Path, dst_root: str | Path, workers: int = 16) -> int:
    """Copy the images in ``df`` from Drive to the fast local disk (skips files already there).

    Reading thousands of small files from Google Drive every epoch is slow; one copy at the start
    makes every epoch read from local disk. Returns the number of files copied.
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    todo = [p for p in df["filepath"] if not (dst_root / p).exists()]

    def copy(rel: str) -> None:
        (dst_root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_root / rel, dst_root / rel)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(copy, todo))
    return len(todo)

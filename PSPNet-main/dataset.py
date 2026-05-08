"""
dataset.py
----------
Robust PyTorch Dataset and DataLoader for Semantic Segmentation.

Handles:
  - Paired image / mask loading with graceful corruption recovery
  - Albumentations augmentation pipeline (train vs. val/test)
  - Automatic train / val / test split
  - Factory function ``build_dataloaders`` for plug-and-play use

Project : PSPNet with Pyramid Pooling
Author  : Staff ML Engineer
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

import config as cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safe image / mask loader
# ---------------------------------------------------------------------------

def _load_image_safe(path: Path) -> Optional[np.ndarray]:
    """
    Load an RGB image from *path*.

    Returns ``None`` on failure so callers can substitute a fallback sample
    instead of crashing the entire training run.
    """
    try:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cv2.imread returned None for {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as exc:
        logger.warning("Corrupted image skipped — %s | reason: %s", path, exc)
        return None


def _load_mask_safe(path: Path) -> Optional[np.ndarray]:
    """
    Load a single-channel segmentation mask from *path*.

    Pixel values must correspond to class IDs (0–NUM_CLASSES-1).
    Returns ``None`` on failure.
    """
    try:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"cv2.imread returned None for {path}")
        return mask
    except Exception as exc:
        logger.warning("Corrupted mask skipped — %s | reason: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# Augmentation pipelines
# ---------------------------------------------------------------------------

def _build_train_transforms(height: int, width: int) -> A.Compose:
    """
    Heavy augmentation pipeline for the training split.

    Designed to improve generalisation across varied weather conditions,
    viewpoints, and lighting — critical for robust sky / landscape
    boundary detection.
    """
    return A.Compose([
        A.RandomResizedCrop(
            height=height, width=width,
            scale=(0.5, 2.0),
            ratio=(0.75, 1.333),
            p=1.0,
        ),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(
            brightness=0.4, contrast=0.4,
            saturation=0.4, hue=0.1,
            p=0.5,
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.RandomBrightnessContrast(p=0.3),
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),
    ])


def _build_val_transforms(height: int, width: int) -> A.Compose:
    """
    Deterministic pipeline for validation and test splits.

    Only resizes and normalises — no stochastic operations so that
    metrics are reproducible across runs.
    """
    return A.Compose([
        A.Resize(height=height, width=width),
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class SegmentationDataset(Dataset):
    """
    PyTorch Dataset for paired image / mask semantic segmentation.

    Directory layout expected under ``root_dir``::

        root_dir/
            images/
                *.jpg  (or *.png)
            masks/
                *.png   (single-channel, pixel values = class IDs)

    Image and mask filenames must share the same stem
    (e.g. ``0001.jpg`` ↔ ``0001.png``).

    Parameters
    ----------
    root_dir : Path
        Root directory containing ``images/`` and ``masks/`` sub-folders.
    file_stems : List[str]
        Explicit list of file stems to include (supports pre-computed splits).
    transform : A.Compose
        Albumentations transform pipeline.
    image_ext : str
        Extension for image files (default ``".jpg"``).
    mask_ext : str
        Extension for mask files (default ``".png"``).
    fallback_on_corrupt : bool
        If True, replace corrupt samples with a zero-filled tensor pair
        rather than raising an exception.
    """

    def __init__(
        self,
        root_dir: Path,
        file_stems: List[str],
        transform: A.Compose,
        image_ext: str = ".jpg",
        mask_ext: str = ".png",
        fallback_on_corrupt: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.stems = file_stems
        self.transform = transform
        self.image_ext = image_ext
        self.mask_ext = mask_ext
        self.fallback_on_corrupt = fallback_on_corrupt

        self._image_dir = self.root_dir / "images"
        self._mask_dir = self.root_dir / "masks"

        logger.info(
            "SegmentationDataset initialised | root=%s | samples=%d",
            self.root_dir, len(self.stems),
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.stems)

    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """
        Return a dict with keys ``"image"`` (C×H×W float32) and
        ``"mask"`` (H×W int64).
        """
        stem = self.stems[index]
        img_path = self._image_dir / f"{stem}{self.image_ext}"
        mask_path = self._mask_dir / f"{stem}{self.mask_ext}"

        image = _load_image_safe(img_path)
        mask = _load_mask_safe(mask_path)

        if image is None or mask is None:
            if self.fallback_on_corrupt:
                logger.debug("Using fallback zeros for index=%d stem=%s", index, stem)
                return self._fallback_sample()
            raise RuntimeError(f"Failed to load sample: {stem}")

        transformed = self.transform(image=image, mask=mask)
        return {
            "image": transformed["image"],                         # float32 C×H×W
            "mask": transformed["mask"].long(),                    # int64  H×W
        }

    # ------------------------------------------------------------------
    def _fallback_sample(self) -> Dict[str, torch.Tensor]:
        """Zero-filled tensors used as a safe replacement for corrupt files."""
        h, w = cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH
        return {
            "image": torch.zeros(3, h, w, dtype=torch.float32),
            "mask": torch.zeros(h, w, dtype=torch.int64),
        }


# ---------------------------------------------------------------------------
# Dataset discovery helpers
# ---------------------------------------------------------------------------

def _discover_stems(
    root_dir: Path,
    image_ext: str = ".jpg",
    mask_ext: str = ".png",
) -> List[str]:
    """
    Return sorted list of file stems that have *both* an image and a mask.

    Unmatched files are logged as warnings and excluded from the dataset.
    """
    img_dir = root_dir / "images"
    mask_dir = root_dir / "masks"

    img_stems = {p.stem for p in img_dir.glob(f"*{image_ext}")}
    mask_stems = {p.stem for p in mask_dir.glob(f"*{mask_ext}")}

    paired = sorted(img_stems & mask_stems)
    unpaired = (img_stems | mask_stems) - (img_stems & mask_stems)

    if unpaired:
        logger.warning(
            "%d unpaired files discovered (no matching image or mask): %s…",
            len(unpaired), list(unpaired)[:5],
        )

    logger.info("Discovered %d paired samples in %s", len(paired), root_dir)
    return paired


def _split_stems(
    stems: List[str],
    train_ratio: float = cfg.TRAIN_RATIO,
    val_ratio: float = cfg.VAL_RATIO,
    seed: int = cfg.SEED,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Randomly split *stems* into train / val / test subsets.

    Parameters
    ----------
    stems : List[str]
        Full list of file stems.
    train_ratio : float
        Fraction allocated to training.
    val_ratio : float
        Fraction allocated to validation.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    Tuple[List[str], List[str], List[str]]
        (train_stems, val_stems, test_stems)
    """
    rng = random.Random(seed)
    shuffled = stems[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_stems = shuffled[:n_train]
    val_stems = shuffled[n_train: n_train + n_val]
    test_stems = shuffled[n_train + n_val:]

    logger.info(
        "Split → train=%d | val=%d | test=%d",
        len(train_stems), len(val_stems), len(test_stems),
    )
    return train_stems, val_stems, test_stems


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    data_root: Optional[Path] = None,
    batch_size: int = cfg.BATCH_SIZE,
    val_batch_size: int = cfg.VAL_BATCH_SIZE,
    num_workers: int = cfg.NUM_WORKERS,
    image_ext: str = ".jpg",
    mask_ext: str = ".png",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Discover data, split into splits, and return three ``DataLoader``s.

    Parameters
    ----------
    data_root : Path, optional
        Root directory; defaults to ``config.DATA_ROOT``.
    batch_size : int
        Training batch size.
    val_batch_size : int
        Validation / test batch size.
    num_workers : int
        Number of parallel data-loading workers.
    image_ext : str
        Image file extension (e.g. ``".jpg"``).
    mask_ext : str
        Mask file extension (e.g. ``".png"``).

    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        ``(train_loader, val_loader, test_loader)``

    Raises
    ------
    FileNotFoundError
        If the data root or required sub-directories are missing.
    RuntimeError
        If fewer than 3 paired samples are discovered.
    """
    root = Path(data_root) if data_root else cfg.DATA_ROOT

    for sub in ("images", "masks"):
        if not (root / sub).exists():
            raise FileNotFoundError(
                f"Missing required sub-directory: {root / sub}\n"
                f"Place images under '{root / 'images'}' and masks under '{root / 'masks'}'."
            )

    stems = _discover_stems(root, image_ext=image_ext, mask_ext=mask_ext)
    if len(stems) < 3:
        raise RuntimeError(
            f"Only {len(stems)} paired samples found — need at least 3."
        )

    train_stems, val_stems, test_stems = _split_stems(stems)

    h, w = cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH
    train_ds = SegmentationDataset(root, train_stems, _build_train_transforms(h, w), image_ext, mask_ext)
    val_ds = SegmentationDataset(root, val_stems, _build_val_transforms(h, w), image_ext, mask_ext)
    test_ds = SegmentationDataset(root, test_stems, _build_val_transforms(h, w), image_ext, mask_ext)

    loader_kwargs = dict(
        pin_memory=cfg.PIN_MEMORY,
        num_workers=num_workers,
        prefetch_factor=cfg.PREFETCH_FACTOR if num_workers > 0 else None,
        persistent_workers=cfg.PERSISTENT_WORKERS if num_workers > 0 else False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,              # batch=1 for per-image latency measurement
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    logger.info(
        "DataLoaders ready | train_batches=%d | val_batches=%d | test_batches=%d",
        len(train_loader), len(val_loader), len(test_loader),
    )
    return train_loader, val_loader, test_loader

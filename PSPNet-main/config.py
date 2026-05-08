"""
config.py
---------
Centralized configuration for the PSPNet Semantic Segmentation project.

All hyperparameters, file paths, dataset class mappings, and hardware
toggles are defined here. No magic numbers should appear in any other
module — always import from this file.

Project : PSPNet with Pyramid Pooling
Author  : Staff ML Engineer
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).parent.resolve()
DATA_ROOT: Path = PROJECT_ROOT / "data"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
LOG_DIR: Path = PROJECT_ROOT / "logs"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

# Create directories on import so callers never need to mkdir manually.
for _dir in (DATA_ROOT, CHECKPOINT_DIR, LOG_DIR, OUTPUT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset — 10-class mapping
# Each entry: class_name -> (class_id, representative_RGB_colour)
# ---------------------------------------------------------------------------
CLASS_INFO: Dict[str, Tuple[int, Tuple[int, int, int]]] = {
    "Sky":        (0, (70,  130, 180)),
    "Landscape":  (1, (34,  139,  34)),
    "Tree":       (2, (0,   100,   0)),
    "Road":       (3, (128, 64,    0)),
    "Building":   (4, (70,  70,   70)),
    "Water":      (5, (0,   0,   255)),
    "Person":     (6, (255, 0,    0)),
    "Vehicle":    (7, (0,   0,   142)),
    "Animal":     (8, (220, 20,   60)),
    "Background": (9, (0,   0,     0)),
}

NUM_CLASSES: int = len(CLASS_INFO)                 # 10
CLASS_NAMES: List[str] = list(CLASS_INFO.keys())
CLASS_IDS: List[int] = [v[0] for v in CLASS_INFO.values()]
IGNORE_INDEX: int = 255                             # pixels to ignore in loss


# ---------------------------------------------------------------------------
# Image & augmentation settings
# ---------------------------------------------------------------------------
IMAGE_HEIGHT: int = 473      # PSPNet canonical training resolution
IMAGE_WIDTH: int = 473
MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)   # ImageNet stats
STD: Tuple[float, float, float]  = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------
BACKBONE: str = "resnet50"               # options: resnet50 | resnet101
PRETRAINED_BACKBONE: bool = True         # load ImageNet pretrained weights
FREEZE_BACKBONE: bool = False            # freeze backbone during training
PPM_POOL_SIZES: List[int] = [1, 2, 3, 6]   # Pyramid Pooling Module scales
PPM_OUT_CHANNELS: int = 512              # channels per PPM branch
DROPOUT_RATE: float = 0.1
AUX_LOSS_WEIGHT: float = 0.4            # paper-recommended auxiliary weight


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 8
VAL_BATCH_SIZE: int = 4
NUM_EPOCHS: int = 50
BASE_LR: float = 1e-2                   # SGD base learning rate
MOMENTUM: float = 0.9
WEIGHT_DECAY: float = 1e-4
LR_POWER: float = 0.9                   # PolyLR exponent
WARMUP_EPOCHS: int = 5
GRAD_CLIP_NORM: float = 1.0             # max gradient norm


# ---------------------------------------------------------------------------
# Hardware & system toggles
# ---------------------------------------------------------------------------
USE_AMP: bool = True                    # Automatic Mixed Precision (FP16)
PIN_MEMORY: bool = True                 # faster CPU→GPU transfer
NUM_WORKERS: int = min(4, multiprocessing.cpu_count())
PREFETCH_FACTOR: int = 2
PERSISTENT_WORKERS: bool = True         # avoid worker restart overhead
SEED: int = 42


# ---------------------------------------------------------------------------
# Dataset split ratios
# ---------------------------------------------------------------------------
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15               # remainder → test


# ---------------------------------------------------------------------------
# Checkpoint & logging
# ---------------------------------------------------------------------------
BEST_CHECKPOINT_NAME: str = "pspnet_best.pth"
LAST_CHECKPOINT_NAME: str = "pspnet_last.pth"
LOG_INTERVAL: int = 10                 # log every N batches
SAVE_EVERY_N_EPOCHS: int = 5


# ---------------------------------------------------------------------------
# Inference / test settings
# ---------------------------------------------------------------------------
INFERENCE_SCALES: List[float] = [0.75, 1.0, 1.25]  # multi-scale test-time
SLIDING_WINDOW_STRIDE: int = 200        # stride for sliding-window inference
TARGET_INFERENCE_MS: float = 50.0       # latency budget (ms)


# ---------------------------------------------------------------------------
# Convenience dataclass for run-time access (optional)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """
    Frozen snapshot of all configuration values.

    Instantiate and pass around instead of importing module globals directly
    when you need a serialisable config object.
    """

    # paths
    data_root: Path = DATA_ROOT
    checkpoint_dir: Path = CHECKPOINT_DIR
    log_dir: Path = LOG_DIR
    output_dir: Path = OUTPUT_DIR

    # dataset
    num_classes: int = NUM_CLASSES
    class_names: List[str] = field(default_factory=lambda: CLASS_NAMES)
    ignore_index: int = IGNORE_INDEX
    image_height: int = IMAGE_HEIGHT
    image_width: int = IMAGE_WIDTH
    mean: Tuple[float, float, float] = MEAN
    std: Tuple[float, float, float] = STD

    # model
    backbone: str = BACKBONE
    pretrained_backbone: bool = PRETRAINED_BACKBONE
    freeze_backbone: bool = FREEZE_BACKBONE
    ppm_pool_sizes: List[int] = field(default_factory=lambda: PPM_POOL_SIZES)
    ppm_out_channels: int = PPM_OUT_CHANNELS
    dropout_rate: float = DROPOUT_RATE
    aux_loss_weight: float = AUX_LOSS_WEIGHT

    # training
    batch_size: int = BATCH_SIZE
    val_batch_size: int = VAL_BATCH_SIZE
    num_epochs: int = NUM_EPOCHS
    base_lr: float = BASE_LR
    momentum: float = MOMENTUM
    weight_decay: float = WEIGHT_DECAY
    lr_power: float = LR_POWER
    warmup_epochs: int = WARMUP_EPOCHS
    grad_clip_norm: float = GRAD_CLIP_NORM

    # hardware
    use_amp: bool = USE_AMP
    pin_memory: bool = PIN_MEMORY
    num_workers: int = NUM_WORKERS
    seed: int = SEED

    # inference
    target_inference_ms: float = TARGET_INFERENCE_MS

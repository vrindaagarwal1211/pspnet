"""
train.py
--------
Training loop for PSPNet semantic segmentation.

Features
~~~~~~~~
- Python ``logging`` throughout — zero ``print()`` calls.
- CLI via ``argparse`` (override any config value without editing files).
- Automatic Mixed Precision (AMP) via ``torch.cuda.amp``.
- PolyLR learning-rate schedule (standard for segmentation).
- Checkpoint saving based on validation mIoU.
- Auxiliary loss weighted by ``config.AUX_LOSS_WEIGHT``.
- Reproducibility via ``set_seed()``.
- Graceful keyboard-interrupt recovery (saves last checkpoint).

Usage
~~~~~
    python train.py
    python train.py --epochs 100 --batch-size 4 --lr 0.005 --no-amp
    python train.py --resume checkpoints/pspnet_last.pth

Project : PSPNet with Pyramid Pooling
Author  : Staff ML Engineer
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

import config as cfg
from dataset import build_dataloaders
from model import PSPNet, build_model

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path, level: int = logging.INFO) -> None:
    """
    Configure the root logger to write to both stdout and a rotating log file.

    Parameters
    ----------
    log_dir : Path
        Directory where ``train.log`` will be written.
    level : int
        Python logging level (default ``logging.INFO``).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root_logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    root_logger.addHandler(fh)

    logging.info("Logging initialised — writing to %s", log_file)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = cfg.SEED) -> None:
    """
    Set random seeds across Python, NumPy, and PyTorch for reproducibility.

    Also enables deterministic CUDA operations where possible.

    Parameters
    ----------
    seed : int
        The random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False   # disable auto-tuner for reproducibility
    logger.info("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# IoU metric helpers
# ---------------------------------------------------------------------------

def compute_iou_per_class(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = cfg.IGNORE_INDEX,
) -> np.ndarray:
    """
    Compute per-class Intersection over Union (IoU).

    Parameters
    ----------
    preds : torch.Tensor
        Predicted class indices of shape ``(N, H, W)``.
    targets : torch.Tensor
        Ground-truth class indices of shape ``(N, H, W)``.
    num_classes : int
        Total number of classes.
    ignore_index : int
        Class index to exclude from evaluation.

    Returns
    -------
    np.ndarray
        Array of shape ``(num_classes,)`` with per-class IoU values.
        NaN indicates a class absent from both prediction and target.
    """
    iou_per_class = np.full(num_classes, np.nan)
    preds_np = preds.cpu().numpy().ravel()
    targets_np = targets.cpu().numpy().ravel()

    # Mask out ignored pixels
    valid = targets_np != ignore_index
    preds_np = preds_np[valid]
    targets_np = targets_np[valid]

    for cls in range(num_classes):
        pred_cls = preds_np == cls
        tgt_cls = targets_np == cls
        intersection = (pred_cls & tgt_cls).sum()
        union = (pred_cls | tgt_cls).sum()
        if union > 0:
            iou_per_class[cls] = intersection / union

    return iou_per_class


def mean_iou(iou_arr: np.ndarray) -> float:
    """Return mean IoU ignoring NaN (absent classes)."""
    valid = iou_arr[~np.isnan(iou_arr)]
    return float(valid.mean()) if len(valid) > 0 else 0.0


# ---------------------------------------------------------------------------
# Learning-rate schedule — PolyLR
# ---------------------------------------------------------------------------

def build_poly_lr_lambda(
    total_iters: int,
    warmup_iters: int,
    power: float = cfg.LR_POWER,
):
    """
    Return a lambda for ``LambdaLR`` implementing:

        lr = base_lr × (1 - iter / total_iters) ^ power

    with a linear warm-up for the first ``warmup_iters`` steps.

    Parameters
    ----------
    total_iters : int
        Total number of optimiser steps.
    warmup_iters : int
        Number of linear warm-up steps.
    power : float
        PolyLR decay exponent (PSPNet paper uses 0.9).
    """
    def lr_lambda(current_iter: int) -> float:
        if current_iter < warmup_iters:
            return current_iter / max(1, warmup_iters)
        progress = (current_iter - warmup_iters) / max(1, total_iters - warmup_iters)
        return max(0.0, (1.0 - progress) ** power)

    return lr_lambda


# ---------------------------------------------------------------------------
# Training & validation steps
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: PSPNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: SGD,
    scheduler: LambdaLR,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    use_amp: bool,
    aux_weight: float = cfg.AUX_LOSS_WEIGHT,
    log_interval: int = cfg.LOG_INTERVAL,
    grad_clip: float = cfg.GRAD_CLIP_NORM,
) -> Dict[str, float]:
    """
    Run one full pass over the training set.

    Parameters
    ----------
    model : PSPNet
        The model to train.
    loader : DataLoader
        Training DataLoader.
    criterion : nn.Module
        Loss function (CrossEntropyLoss).
    optimizer : SGD
        Optimiser.
    scheduler : LambdaLR
        Learning-rate scheduler (stepped each batch).
    scaler : GradScaler
        AMP gradient scaler.
    device : torch.device
        Target device.
    epoch : int
        Current epoch number (for logging).
    use_amp : bool
        Whether to use Automatic Mixed Precision.
    aux_weight : float
        Weight for auxiliary loss.
    log_interval : int
        Log metrics every N batches.
    grad_clip : float
        Maximum gradient norm (0 = disabled).

    Returns
    -------
    Dict[str, float]
        ``{"loss": ..., "main_loss": ..., "aux_loss": ...}``
    """
    model.train()
    total_loss = aux_loss_total = main_loss_total = 0.0
    t0 = time.perf_counter()

    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            main_out, aux_out = model(images)
            main_loss = criterion(main_out, masks)

            if aux_out is not None:
                aux_loss = criterion(aux_out, masks)
                loss = main_loss + aux_weight * aux_loss
            else:
                aux_loss = torch.tensor(0.0, device=device)
                loss = main_loss

        scaler.scale(loss).backward()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        main_loss_total += main_loss.item()
        aux_loss_total += aux_loss.item()

        if (batch_idx + 1) % log_interval == 0:
            elapsed = time.perf_counter() - t0
            lr_now = scheduler.get_last_lr()[0]
            logger.info(
                "Epoch %03d | Batch %04d/%04d | loss=%.4f | main=%.4f | aux=%.4f "
                "| lr=%.6f | %.2fs/batch",
                epoch, batch_idx + 1, len(loader),
                loss.item(), main_loss.item(), aux_loss.item(),
                lr_now, elapsed / log_interval,
            )
            t0 = time.perf_counter()

    n = len(loader)
    return {
        "loss": total_loss / n,
        "main_loss": main_loss_total / n,
        "aux_loss": aux_loss_total / n,
    }


@torch.no_grad()
def validate(
    model: PSPNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    num_classes: int = cfg.NUM_CLASSES,
) -> Dict[str, float]:
    """
    Evaluate the model on the validation set.

    Parameters
    ----------
    model : PSPNet
        Model in eval mode.
    loader : DataLoader
        Validation DataLoader.
    criterion : nn.Module
        Loss function.
    device : torch.device
        Target device.
    use_amp : bool
        Use AMP during forward pass.
    num_classes : int
        Number of classes.

    Returns
    -------
    Dict[str, float]
        ``{"val_loss": ..., "mIoU": ..., **per_class_IoU}``
    """
    model.eval()
    total_loss = 0.0
    all_preds: list = []
    all_targets: list = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            main_out, _ = model(images)   # aux head disabled in eval mode
            loss = criterion(main_out, masks)

        total_loss += loss.item()
        preds = main_out.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    all_preds_t = torch.cat(all_preds, dim=0)
    all_targets_t = torch.cat(all_targets, dim=0)
    iou_per_cls = compute_iou_per_class(all_preds_t, all_targets_t, num_classes)
    miou = mean_iou(iou_per_cls)

    metrics: Dict[str, float] = {
        "val_loss": total_loss / len(loader),
        "mIoU": miou,
    }
    for i, name in enumerate(cfg.CLASS_NAMES):
        metrics[f"IoU_{name}"] = float(iou_per_cls[i]) if not np.isnan(iou_per_cls[i]) else 0.0

    logger.info(
        "Validation | val_loss=%.4f | mIoU=%.4f | Sky_IoU=%.4f | Landscape_IoU=%.4f",
        metrics["val_loss"], miou,
        metrics.get("IoU_Sky", 0.0), metrics.get("IoU_Landscape", 0.0),
    )
    return metrics


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    epoch: int,
    model: PSPNet,
    optimizer: SGD,
    scheduler: LambdaLR,
    scaler: GradScaler,
    best_miou: float,
    metrics: Dict[str, float],
) -> None:
    """Save full training state to *path*."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_miou": best_miou,
            "metrics": metrics,
        },
        path,
    )
    logger.info("Checkpoint saved → %s", path)


def load_checkpoint(
    path: Path,
    model: PSPNet,
    optimizer: Optional[SGD] = None,
    scheduler: Optional[LambdaLR] = None,
    scaler: Optional[GradScaler] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, float]:
    """
    Load a checkpoint and restore model (and optionally optimiser) state.

    Returns
    -------
    Tuple[int, float]
        ``(start_epoch, best_miou)``
    """
    ckpt = torch.load(path, map_location=device or "cpu")
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    start_epoch = ckpt.get("epoch", 0) + 1
    best_miou = ckpt.get("best_miou", 0.0)
    logger.info(
        "Checkpoint loaded ← %s | start_epoch=%d | best_mIoU=%.4f",
        path, start_epoch, best_miou,
    )
    return start_epoch, best_miou


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments, allowing override of config values."""
    parser = argparse.ArgumentParser(
        description="Train PSPNet for semantic segmentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=cfg.DATA_ROOT,
                        help="Root directory of the dataset.")
    parser.add_argument("--checkpoint-dir", type=Path, default=cfg.CHECKPOINT_DIR)
    parser.add_argument("--epochs", type=int, default=cfg.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=cfg.BASE_LR)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to checkpoint to resume from.")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable Automatic Mixed Precision.")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze backbone during training.")
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full training pipeline."""
    args = parse_args()

    setup_logging(cfg.LOG_DIR, level=getattr(logging, args.log_level))
    set_seed(args.seed)

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s | VRAM: %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    use_amp = cfg.USE_AMP and not args.no_amp and device.type == "cuda"
    logger.info("AMP enabled: %s", use_amp)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_loader, val_loader, _ = build_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = build_model(
        freeze_backbone=args.freeze_backbone,
        use_aux=True,
        device=device,
    )

    # ------------------------------------------------------------------
    # Loss — CrossEntropy with ignore_index for unlabelled pixels
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.IGNORE_INDEX).to(device)

    # ------------------------------------------------------------------
    # Optimiser — SGD with momentum (standard for PSPNet)
    # ------------------------------------------------------------------
    optimizer = SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=cfg.MOMENTUM,
        weight_decay=cfg.WEIGHT_DECAY,
        nesterov=True,
    )

    # ------------------------------------------------------------------
    # LR scheduler — PolyLR (stepped every iteration)
    # ------------------------------------------------------------------
    total_iters = args.epochs * len(train_loader)
    warmup_iters = cfg.WARMUP_EPOCHS * len(train_loader)
    lr_lambda = build_poly_lr_lambda(total_iters, warmup_iters)
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    # ------------------------------------------------------------------
    # AMP scaler
    # ------------------------------------------------------------------
    scaler = GradScaler(enabled=use_amp)

    # ------------------------------------------------------------------
    # Resume from checkpoint
    # ------------------------------------------------------------------
    start_epoch = 1
    best_miou = 0.0

    if args.resume:
        if args.resume.exists():
            start_epoch, best_miou = load_checkpoint(
                args.resume, model, optimizer, scheduler, scaler, device
            )
        else:
            logger.warning("Resume checkpoint not found: %s — starting fresh.", args.resume)

    ckpt_dir = args.checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("Starting training | epochs=%d | batches/epoch=%d", args.epochs, len(train_loader))
    logger.info("=" * 70)

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.perf_counter()

            # ---- Train ----
            train_metrics = train_one_epoch(
                model, train_loader, criterion,
                optimizer, scheduler, scaler,
                device, epoch, use_amp,
            )

            # ---- Validate ----
            val_metrics = validate(
                model, val_loader, criterion, device, use_amp
            )

            epoch_time = time.perf_counter() - epoch_start
            miou = val_metrics["mIoU"]

            logger.info(
                "Epoch %03d complete | time=%.1fs | train_loss=%.4f | "
                "val_loss=%.4f | mIoU=%.4f | Sky_IoU=%.4f | Landscape_IoU=%.4f",
                epoch, epoch_time,
                train_metrics["loss"], val_metrics["val_loss"],
                miou, val_metrics.get("IoU_Sky", 0.0),
                val_metrics.get("IoU_Landscape", 0.0),
            )

            # ---- Save best checkpoint ----
            if miou > best_miou:
                best_miou = miou
                save_checkpoint(
                    ckpt_dir / cfg.BEST_CHECKPOINT_NAME,
                    epoch, model, optimizer, scheduler, scaler,
                    best_miou, val_metrics,
                )
                logger.info("★ New best mIoU: %.4f", best_miou)

            # ---- Save periodic checkpoint ----
            if epoch % cfg.SAVE_EVERY_N_EPOCHS == 0:
                save_checkpoint(
                    ckpt_dir / cfg.LAST_CHECKPOINT_NAME,
                    epoch, model, optimizer, scheduler, scaler,
                    best_miou, val_metrics,
                )

    except KeyboardInterrupt:
        logger.warning("Training interrupted — saving last checkpoint.")
        save_checkpoint(
            ckpt_dir / cfg.LAST_CHECKPOINT_NAME,
            epoch, model, optimizer, scheduler, scaler,
            best_miou, val_metrics if "val_metrics" in dir() else {},
        )

    logger.info("Training complete | best_mIoU=%.4f", best_miou)


if __name__ == "__main__":
    main()
